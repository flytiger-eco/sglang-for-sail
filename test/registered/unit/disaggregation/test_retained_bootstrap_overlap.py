"""CPU tests for bounded, non-retrying bootstrap overlap."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.disaggregation import prefill
from sglang.srt.disaggregation.base import KVPoll
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestRetainedBootstrapOverlap(CustomTestCase):
    def setUp(self):
        self.req = NS(
            rid="retained",
            bootstrap_host="127.0.0.1",
            is_retracted=False,
            origin_input_ids=list(range(100)),
            pending_bootstrap=True,
            retain_bootstrap_kv=True,
            metadata_buffer_index=-1,
            finished_reason=None,
            to_finish=None,
        )
        self.allocator = NS(
            available_size=Mock(return_value=1000),
            page_size=64,
            mamba_slot_full_token_cost=Mock(return_value=10),
            mamba_allocator=NS(schedulable_available_size=Mock(return_value=10)),
        )
        self.scheduler = NS(
            waiting_queue=[],
            processed_tokens_counter=0,
            chunked_req=None,
            disagg_prefill_inflight_queue=[],
            running_batch=NS(reqs=[]),
            last_batch=None,
            token_to_kv_pool_allocator=self.allocator,
            req_to_token_pool=NS(available_size=Mock(return_value=10)),
            scheduler_stage_metrics=None,
            tree_cache=NS(
                full_evictable_size=Mock(return_value=0),
                mamba_evictable_size=Mock(return_value=0),
            ),
        )
        self.queue = prefill.PrefillBootstrapQueue.__new__(
            prefill.PrefillBootstrapQueue
        )
        self.queue.retained_bootstrap_overlap = True
        self.queue.scheduler = self.scheduler
        self.queue.scheduler_stage_metrics = None

    def test_idle_capacity_admits(self):
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))

    def test_opt_in_and_retracted_and_fake(self):
        self.queue.retained_bootstrap_overlap = False
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))
        self.queue.retained_bootstrap_overlap = True
        self.req.is_retracted = True
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))
        self.req.is_retracted = False
        self.req.bootstrap_host = prefill.FAKE_BOOTSTRAP_HOST
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))

    def test_write_through_partial_swa_branch_cannot_bypass_protection(self):
        self.req.swa_branching_seqlen = 129
        self.req.kv = NS(cache_protected_len=128)
        with patch.object(prefill, "_uses_write_through_cache", return_value=True):
            self.assertFalse(self.queue.can_retain_bootstrap(self.req))
            self.req.kv.cache_protected_len = 129
            self.assertTrue(self.queue.can_retain_bootstrap(self.req))

    def test_busy_scheduler_does_not_admit(self):
        for field, value in (
            ("waiting_queue", [self.req]),
            ("chunked_req", self.req),
            ("disagg_prefill_inflight_queue", [self.req]),
            ("running_batch", NS(reqs=[self.req])),
            ("last_batch", NS(reqs=[self.req])),
        ):
            with self.subTest(field=field):
                old = getattr(self.scheduler, field)
                setattr(self.scheduler, field, value)
                self.assertFalse(self.queue.can_retain_bootstrap(self.req))
                setattr(self.scheduler, field, old)

    def _setup_bootstrap_poll(self):
        other = NS(**vars(self.req))
        other.rid = "second-retained"
        for req in (self.req, other):
            req.disagg_kv_sender = Mock()
            req.prefill_attempt_count = 0
            req.time_stats = Mock()
        self.queue.queue = [self.req, other]
        self.queue.pp_size = 1
        self.queue.ensure_metadata_buffer = Mock(return_value=True)
        self.scheduler.attn_cp_cpu_group = None
        self.scheduler.attn_tp_cpu_group = None
        return other

    def _pop_pending(self):
        with (
            patch.object(
                prefill,
                "poll_and_all_reduce_attn_cp_tp_group",
                return_value=[KVPoll.Bootstrapping] * len(self.queue.queue),
            ),
            patch.object(
                prefill,
                "get_disagg",
                return_value=NS(
                    optimistic_prefill_attempts=0,
                    disaggregation_decode_allocation_policy="max",
                ),
            ),
        ):
            return self.queue.pop_bootstrapped()

    def test_only_one_early_admission_per_poll(self):
        other = self._setup_bootstrap_poll()
        admitted = self._pop_pending()
        self.assertEqual(admitted, [self.req])
        self.assertEqual(self.queue.queue, [other])
        self.scheduler.waiting_queue.extend(admitted)
        self.assertEqual(self._pop_pending(), [])

    def test_cancelled_queued_request_does_not_leave_stale_guard(self):
        other = self._setup_bootstrap_poll()
        self.scheduler.waiting_queue.extend(self._pop_pending())
        # Scheduler.abort_request removes a queued Req without setting its
        # pending_bootstrap/finished flags. No persistent guard may retain it.
        self.scheduler.waiting_queue.clear()
        self.assertTrue(self.req.pending_bootstrap)
        self.assertEqual(self._pop_pending(), [other])

    def test_metadata_allocation_failure_does_not_consume_admission(self):
        other = self._setup_bootstrap_poll()
        self.queue.ensure_metadata_buffer.side_effect = [False, True]
        self.assertEqual(self._pop_pending(), [other])
        self.assertEqual(self.queue.queue, [self.req])
        self.assertEqual(self.req.prefill_attempt_count, 0)

    def test_full_prompt_and_state_headroom(self):
        self.allocator.available_size.return_value = 347
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))
        self.allocator.available_size.return_value = 348
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))
        self.allocator.mamba_allocator.schedulable_available_size.return_value = 1
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))
        self.allocator.mamba_allocator.schedulable_available_size.return_value = 2
        self.scheduler.req_to_token_pool.available_size.return_value = 1
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))

    def test_never_force_retries_retained_state(self):
        with prefill.envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.override(1):
            self.assertFalse(prefill.should_force_retry(self.req))

    def test_warm_unlocked_cache_can_be_reclaimed(self):
        self.allocator.available_size.return_value = 0
        self.allocator.mamba_allocator.schedulable_available_size.return_value = 0
        self.scheduler.tree_cache.full_evictable_size.return_value = 348
        self.scheduler.tree_cache.mamba_evictable_size.return_value = 2
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))
        # In-flight/locked cache entries are excluded by these cache APIs.
        self.scheduler.tree_cache.full_evictable_size.return_value = 347
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))
        self.scheduler.tree_cache.full_evictable_size.return_value = 348
        self.scheduler.tree_cache.mamba_evictable_size.return_value = 1
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))

    def test_pending_chunk_keeps_state_despite_ready_peer(self):
        # The old retry path releases request-owned state on a ready peer.
        req = Mock(pending_bootstrap=True, retain_bootstrap_kv=True)
        scheduler = Mock(chunked_req=req, enable_overlap=False)
        scheduler.check_bootstrap.return_value = False
        scheduler.has_bootstrapped_waiting_req.return_value = True
        running = NS(batch_is_full=True)
        with patch.object(prefill, "is_aborted", return_value=False):
            prefill.SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
                scheduler, last_batch=None, running_batch=running
            )
        self.assertIs(scheduler.chunked_req, req)
        scheduler.optimistic_release_and_requeue.assert_not_called()
        scheduler.send_kv_chunk.assert_not_called()
        scheduler.checkpoint_disagg_prefill.assert_called_once_with(req)
        self.assertFalse(running.batch_is_full)

    def test_no_transfer_before_metadata_and_failure_cleans(self):
        scheduler = Mock()
        fn = prefill.SchedulerDisaggregationPrefillMixin.handle_pending_bootstrap
        self.assertFalse(fn(scheduler, self.req, KVPoll.Bootstrapping))
        scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap.assert_not_called()
        self.assertTrue(fn(scheduler, self.req, KVPoll.WaitingForInput))
        scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap.assert_called_once_with(
            self.req
        )
        self.assertFalse(fn(scheduler, self.req, KVPoll.Failed))
        scheduler.handle_bootstrap_failure.assert_called_once_with(self.req)

    def test_finalize_honors_decode_prefix_and_initializes_once(self):
        self.req.time_stats = Mock()
        self.req.disagg_kv_sender = Mock()
        self.req.disagg_kv_sender.pop_decode_prefix_len.return_value = 64
        self.queue.ensure_metadata_buffer = Mock(return_value=True)
        self.req.metadata_buffer_index = 7
        self.assertTrue(self.queue.finalize_bootstrap(self.req))
        self.req.disagg_kv_sender.init.assert_called_once_with(1, 7)
        self.assertEqual(self.req.start_send_idx, 64)
        self.assertFalse(self.req.pending_bootstrap)
        with self.assertRaises(AssertionError):
            self.queue.finalize_bootstrap(self.req)


if __name__ == "__main__":
    unittest.main()
