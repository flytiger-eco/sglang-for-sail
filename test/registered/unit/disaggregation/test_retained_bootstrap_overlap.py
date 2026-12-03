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
            policy=Mock(),
            forward_ct=0,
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

    def test_ready_peer_gets_last_slot_before_optimistic_peer(self):
        """A peer with published destinations can use the last slot this poll."""
        ready = self._setup_bootstrap_poll()
        del self.queue.ensure_metadata_buffer
        self.queue.req_to_metadata_buffer_idx_allocator = (
            prefill.ReqToMetadataIdxAllocator(1)
        )
        ready.disagg_kv_sender.pop_decode_prefix_len.return_value = 0
        with (
            patch.object(
                prefill,
                "poll_and_all_reduce_attn_cp_tp_group",
                return_value=[KVPoll.Bootstrapping, KVPoll.WaitingForInput],
            ),
            patch.object(self.queue, "can_prefill_before_bootstrap", return_value=True),
        ):
            self.assertEqual(self.queue.pop_bootstrapped(), [ready])
        self.assertEqual(self.queue.queue, [self.req])
        self.assertFalse(ready.pending_bootstrap)
        self.assertEqual(ready.metadata_buffer_index, 0)
        self.assertEqual(self.req.prefill_attempt_count, 0)

    def test_peer_ready_time_precedes_local_slot_release(self):
        """Time waiting for a local slot must not extend the peer handshake."""
        ready = self._setup_bootstrap_poll()
        from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats

        ready.time_stats = SchedulerReqTimeStats()
        ready.disagg_kv_sender.pop_decode_prefix_len.return_value = 0
        self.queue.ensure_metadata_buffer.side_effect = [False, True]
        self.assertFalse(self.queue.finalize_bootstrap(ready))
        first_ready = ready.time_stats.bootstrap_done_time
        self.assertGreater(first_ready, 0)
        self.assertTrue(ready.pending_bootstrap)
        self.assertTrue(self.queue.finalize_bootstrap(ready))
        self.assertEqual(ready.time_stats.bootstrap_done_time, first_ready)
        self.assertFalse(ready.pending_bootstrap)

    def test_waiting_peer_becomes_ready_behind_an_optimistic_peer(self):
        """A ready waiter gets the next FCFS opportunity while its neighbor can still run optimistically."""
        ready = self._setup_bootstrap_poll()
        ready.disagg_kv_sender.pop_decode_prefix_len.return_value = 0
        old_ready = NS(**vars(ready))
        old_ready.pending_bootstrap = False
        self.scheduler.waiting_queue = [old_ready, self.req, ready]
        self.scheduler.disagg_prefill_bootstrap_queue = self.queue
        with patch.object(
            prefill,
            "poll_and_all_reduce_attn_cp_tp_group",
            return_value=[
                KVPoll.WaitingForInput,
                KVPoll.Bootstrapping,
                KVPoll.WaitingForInput,
            ],
        ):
            prefill.SchedulerDisaggregationPrefillMixin.resolve_waiting_queue_bootstrap(
                self.scheduler
            )
        self.scheduler.policy = NS(policy=prefill.CacheAgnosticPolicy.FCFS)
        self.scheduler.enable_priority_scheduling = False
        order = (
            prefill.SchedulerDisaggregationPrefillMixin.disagg_prefill_admission_order
        )
        self.assertEqual(order(self.scheduler), [old_ready, ready, self.req])
        self.assertEqual(self.scheduler.waiting_queue, [old_ready, self.req, ready])
        self.scheduler.enable_priority_scheduling = True
        self.assertIs(order(self.scheduler), self.scheduler.waiting_queue)
        self.scheduler.enable_priority_scheduling = False
        self.req.pending_bootstrap = False
        self.assertEqual(order(self.scheduler), [old_ready, self.req, ready])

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

    def _park_retained_request(self):
        parked = NS(**vars(self.req))
        parked.rid = "completed-retained"
        parked.inflight_middle_chunks = 0
        parked.metadata_buffer_index = 7
        parked.kv = NS(holds_kv=True, holds_mamba=True)
        self.scheduler.disagg_prefill_inflight_queue = [parked]
        self.queue.retained_bootstrap_max_requests = 2
        return parked

    def test_retained_request_limit_is_one_or_two(self):
        for limit in (1, 2):
            with prefill.envs.SGLANG_DISAGG_RETAINED_BOOTSTRAP_MAX_REQUESTS.override(
                limit
            ):
                self.assertEqual(prefill._get_retained_bootstrap_max_requests(), limit)
        for limit in (-1, 0, 3):
            with (
                self.subTest(limit=limit),
                prefill.envs.SGLANG_DISAGG_RETAINED_BOOTSTRAP_MAX_REQUESTS.override(
                    limit
                ),
                self.assertRaises(ValueError),
            ):
                prefill._get_retained_bootstrap_max_requests()

    def test_second_parked_request_requires_explicit_limit_two(self):
        self._park_retained_request()
        self.queue.retained_bootstrap_max_requests = 1
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))
        self.queue.retained_bootstrap_max_requests = 2
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))
        self.queue.retained_bootstrap_max_requests = 3
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))

    def test_third_request_is_not_admitted(self):
        parked = self._park_retained_request()
        second = NS(**vars(parked))
        second.rid = "second-completed-retained"
        self.scheduler.disagg_prefill_inflight_queue.append(second)
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))

    def test_limit_two_still_adds_only_one_request_per_poll(self):
        self._park_retained_request()
        other = self._setup_bootstrap_poll()
        admitted = self._pop_pending()
        self.assertEqual(admitted, [self.req])
        self.assertEqual(self.queue.queue, [other])
        self.scheduler.waiting_queue.extend(admitted)
        self.assertEqual(self._pop_pending(), [])

    def test_second_request_does_not_bypass_active_compute(self):
        self._park_retained_request()
        for field, value in (
            ("waiting_queue", [self.req]),
            ("chunked_req", self.req),
            ("running_batch", NS(reqs=[self.req])),
            ("last_batch", NS(reqs=[self.req])),
            ("result_queue", [object()]),
        ):
            with self.subTest(field=field):
                old = getattr(self.scheduler, field, None)
                setattr(self.scheduler, field, value)
                self.assertFalse(self.queue.can_retain_bootstrap(self.req))
                setattr(self.scheduler, field, old)

    def test_only_completed_owned_pending_retained_request_qualifies(self):
        parked = self._park_retained_request()
        for field, value in (
            ("retain_bootstrap_kv", False),
            ("pending_bootstrap", False),
            ("is_retracted", True),
            ("inflight_middle_chunks", 1),
            ("metadata_buffer_index", -1),
            ("kv", NS(holds_kv=False, holds_mamba=False)),
        ):
            with self.subTest(field=field):
                old = getattr(parked, field)
                setattr(parked, field, value)
                self.assertFalse(self.queue.can_retain_bootstrap(self.req))
                setattr(parked, field, old)
        with patch.object(prefill, "is_aborted", return_value=True):
            self.assertFalse(self.queue.can_retain_bootstrap(self.req))

    def test_same_request_cannot_occupy_both_positions(self):
        parked = self._park_retained_request()
        self.assertFalse(self.queue.can_retain_bootstrap(parked))
        self.req.rid = parked.rid
        self.assertFalse(self.queue.can_retain_bootstrap(self.req))

    def test_second_request_keeps_full_resource_headroom(self):
        self._park_retained_request()
        for getter, unavailable in (
            (self.allocator.available_size, 347),
            (self.allocator.mamba_allocator.schedulable_available_size, 1),
            (self.scheduler.req_to_token_pool.available_size, 1),
        ):
            old = getter.return_value
            getter.return_value = unavailable
            self.assertFalse(self.queue.can_retain_bootstrap(self.req))
            getter.return_value = old
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))

    def test_second_metadata_failure_does_not_consume_admission(self):
        self._park_retained_request()
        other = self._setup_bootstrap_poll()
        self.queue.ensure_metadata_buffer.side_effect = [False, True]
        self.assertEqual(self._pop_pending(), [other])
        self.assertEqual(self.queue.queue, [self.req])
        self.assertEqual(self.req.prefill_attempt_count, 0)

    def test_cancelled_second_waiter_releases_metadata_and_capacity(self):
        self._park_retained_request()
        other = self._setup_bootstrap_poll()
        self.scheduler.waiting_queue.extend(self._pop_pending())
        self.req.metadata_buffer_index = 8
        self.req.kv = NS(holds_kv=False, holds_mamba=False)
        self.scheduler.clear_pending_chunk_send = Mock()
        self.scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        release = prefill.SchedulerDisaggregationPrefillMixin.release_aborted_prefill_waiting_req
        release(self.scheduler, self.req)
        self.req.disagg_kv_sender.abort.assert_called_once()
        self.scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(
            8
        )
        self.assertEqual(self.req.metadata_buffer_index, -1)
        self.assertFalse(self.req.pending_bootstrap)
        self.scheduler.waiting_queue.clear()
        self.assertEqual(self._pop_pending(), [other])

    def test_terminal_inflight_cleanup_leaves_no_persistent_guard(self):
        parked = self._park_retained_request()
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))
        # Terminal cleanup removes the queue member and releases its ownership.
        self.scheduler.disagg_prefill_inflight_queue.clear()
        parked.pending_bootstrap = False
        parked.metadata_buffer_index = -1
        parked.kv.holds_kv = parked.kv.holds_mamba = False
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))

    def _configure_inflight_cleanup(self, parked):
        parked.disagg_kv_sender = Mock(kv_mgr=None)
        parked.disagg_kv_sender.pop_decode_prefix_len.return_value = 64
        parked.time_stats = Mock()
        parked.time_stats.compute_and_observe_kv_transfer_metrics.return_value = {}
        parked.bootstrap_room = 123
        parked.cache_request_handle = object()
        parked.return_logprob = False
        parked.return_routed_experts = False
        self.scheduler.disagg_prefill_bootstrap_queue = self.queue
        self.scheduler.attn_cp_cpu_group = None
        self.scheduler.attn_tp_cpu_group = None
        self.scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        self.scheduler.clear_pending_chunk_send = Mock()
        self.scheduler.output_streamer = Mock()
        self.scheduler.metrics_reporter = NS(enable_metrics=False)
        self.scheduler.tree_cache.finish = Mock()
        self.scheduler.checkpoint_disagg_prefill = Mock()
        self.scheduler.send_kv_chunk = Mock()
        mixin = prefill.SchedulerDisaggregationPrefillMixin
        self.scheduler.handle_pending_bootstrap = lambda req, poll: (
            mixin.handle_pending_bootstrap(self.scheduler, req, poll)
        )
        self.scheduler.handle_bootstrap_failure = lambda req: (
            mixin.handle_bootstrap_failure(self.scheduler, req)
        )
        return mixin.process_disagg_prefill_inflight_queue

    def test_parked_failure_or_cancel_releases_ownership_and_capacity(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                parked = self._park_retained_request()
                poll = self._configure_inflight_cleanup(parked)
                with (
                    patch.object(prefill, "get_parallel", return_value=NS(tp_rank=0)),
                    patch.object(
                        prefill, "is_transfer_cancelled", return_value=cancelled
                    ),
                    patch.object(prefill, "prepare_abort") as abort,
                    patch.object(prefill, "release_kv_cache") as release,
                    patch.object(
                        prefill,
                        "poll_and_all_reduce_attn_cp_tp_group",
                        return_value=[KVPoll.Failed],
                    ),
                ):
                    poll(self.scheduler)
                release.assert_called_once_with(
                    parked, self.scheduler.tree_cache, checkpoint=False
                )
                self.scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(
                    7
                )
                self.assertEqual(parked.metadata_buffer_index, -1)
                self.assertFalse(parked.pending_bootstrap)
                self.assertEqual(self.scheduler.disagg_prefill_inflight_queue, [])
                self.assertEqual(
                    abort.call_args.kwargs["status_code"], None if cancelled else 500
                )
                self.assertTrue(self.queue.can_retain_bootstrap(self.req))

    def test_parked_request_keeps_resources_until_real_transfer_success(self):
        parked = self._park_retained_request()
        poll = self._configure_inflight_cleanup(parked)
        with (
            patch.object(prefill, "release_kv_cache") as release,
            patch.object(
                prefill,
                "get_disagg",
                return_value=NS(
                    optimistic_prefill_attempts=0,
                    disaggregation_decode_allocation_policy="max",
                ),
            ),
            patch.object(
                prefill,
                "poll_and_all_reduce_attn_cp_tp_group",
                side_effect=[
                    [KVPoll.Bootstrapping],
                    [KVPoll.WaitingForInput],
                    [KVPoll.Success],
                ],
            ),
        ):
            poll(self.scheduler)
            self.assertTrue(parked.pending_bootstrap)
            self.scheduler.send_kv_chunk.assert_not_called()
            release.assert_not_called()
            poll(self.scheduler)
            self.assertFalse(parked.pending_bootstrap)
            self.scheduler.send_kv_chunk.assert_called_once_with(
                parked, last_chunk=True
            )
            release.assert_not_called()
            self.assertFalse(self.queue.can_retain_bootstrap(self.req))
            self.assertEqual(poll(self.scheduler), [parked])
        release.assert_called_once_with(
            parked, self.scheduler.tree_cache, checkpoint=True
        )
        self.scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(
            7
        )
        self.assertEqual(self.scheduler.disagg_prefill_inflight_queue, [])
        self.assertTrue(self.queue.can_retain_bootstrap(self.req))

    def test_ready_request_bypasses_no_new_gate(self):
        parked = self._park_retained_request()
        second = NS(**vars(parked))
        second.rid = "second-completed-retained"
        self.scheduler.disagg_prefill_inflight_queue.append(second)
        self._setup_bootstrap_poll()
        self.queue.queue = [self.req]
        self.req.retain_bootstrap_kv = False
        self.queue.finalize_bootstrap = Mock(return_value=True)
        with patch.object(
            prefill,
            "poll_and_all_reduce_attn_cp_tp_group",
            return_value=[KVPoll.WaitingForInput],
        ):
            self.assertEqual(self.queue.pop_bootstrapped(), [self.req])
        self.queue.finalize_bootstrap.assert_called_once_with(self.req)


if __name__ == "__main__":
    unittest.main()
