import time
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import (
    WAITING_PREFIX_REFRESH_INTERVAL,
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    SchedulePolicy,
)
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

OLDER_PREFIX = [1, 2, 3, 4]
NEWER_PREFIX = [5, 6, 7, 8]


class TestFcfsWaitingPrefixRefresh(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        torch.set_default_device(None)

    def _make_cache(self, eviction_policy, size=16):
        kv_cache = MHATokenToKVPool(
            size=size,
            page_size=1,
            dtype=torch.float16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = TokenToKVPoolAllocator(
            size=size,
            dtype=torch.float16,
            device="cpu",
            kvcache=kv_cache,
            need_sort=False,
        )
        cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=ReqToTokenPool(
                    size=8, max_context_len=64, device="cpu", enable_memory_saver=False
                ),
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                eviction_policy=eviction_policy,
                enable_kv_cache_events=False,
            )
        )
        return cache

    def _run_and_evict_one_prefix(self, eviction_policy, second_refresh_time=None):
        cache = self._make_cache(eviction_policy)
        for tokens, slots in (
            (OLDER_PREFIX, [10, 11, 12, 13]),
            (NEWER_PREFIX, [20, 21, 22, 23]),
        ):
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", tokens)),
                    value=torch.tensor(slots, dtype=torch.int64),
                )
            )
            time.sleep(0.005)
        queue = [
            Req(rid, "", array("q", tokens + [9]), SamplingParams())
            for rid, tokens in ((1, OLDER_PREFIX), (2, NEWER_PREFIX))
        ]
        publish(
            ServerArgs(model_path="dummy", radix_eviction_policy=eviction_policy),
            role="test",
        )
        policy = SchedulePolicy("fcfs", cache, False, False, False)
        # Isolate the scheduler clock from the radix cache's recency timestamps.
        with patch("sglang.srt.managers.schedule_policy.time", create=True) as clock:
            clock.monotonic.return_value = 100.0
            policy.calc_priority(queue)
            if second_refresh_time is not None:
                cache.touch_prefix(RadixKey(array("q", NEWER_PREFIX)))
                clock.monotonic.return_value = second_refresh_time
                policy.calc_priority(queue)
        cache.evict(EvictParams(num_tokens=len(OLDER_PREFIX)))
        return [
            cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", tokens)))
            ).device_prefix_len
            for tokens in (OLDER_PREFIX, NEWER_PREFIX)
        ]

    def test_lru_evicts_the_prefix_furthest_from_admission(self):
        self.assertEqual(self._run_and_evict_one_prefix("lru"), [4, 0])

    def test_rank_local_clock_does_not_change_eviction(self):
        before_interval = self._run_and_evict_one_prefix("lru", 100.49)
        after_interval = self._run_and_evict_one_prefix("lru", 100.51)
        self.assertEqual(before_interval, [0, 4])
        self.assertEqual(after_interval, before_interval)

    def _run_bootstrap_eviction(self, strategy):
        publish(ServerArgs(model_path="dummy"), role="test")
        # At 0.7s per admission, these peers wait about 25s behind earlier work.
        depth = 36
        cache = self._make_cache("lru", size=8 * depth)
        policy = SchedulePolicy("fcfs", cache, False, False, False)
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.queue = []
        queue.pp_size = 1
        queue.scheduler_stage_metrics = None
        queue.scheduler = SimpleNamespace(
            policy=policy,
            forward_ct=0,
            waiting_queue=[],
            processed_tokens_counter=0,
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
            token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
        )
        queue.create_sender = Mock(return_value=True)
        queue.ensure_metadata_buffer = lambda req: req is queue.queue[0]
        older, targets, competitors = [], [], []
        for i in range(depth * 3):
            tokens = array("q", [i] * 4)
            req = Req(str(i), "", tokens + array("q", [99]), SamplingParams())
            req.disagg_kv_sender = Mock()
            req.disagg_kv_sender.pop_decode_prefix_len.return_value = 0
            req.pending_bootstrap = True
            if i < depth:
                older.append(req)
            else:
                cache.insert(
                    InsertParams(
                        key=RadixKey(tokens),
                        value=cache.token_to_kv_pool_allocator.alloc(4),
                    )
                )
                (targets if i < 2 * depth else competitors).append(req)

        def touch(req):
            cache.touch_prefix(RadixKey(req.origin_input_ids))

        # Previous turns finish. Their follow-ups arrive one second later.
        for req in targets:
            touch(req)
        for req in older + targets:
            queue.add(req, 1)
        if strategy == "intake":
            for req in targets:
                touch(req)
        with (
            envs.SGLANG_ENABLE_WAITING_PREFIX_REFRESH.override(strategy == "queue"),
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                side_effect=lambda senders, *_: [KVPoll.WaitingForInput] * len(senders),
            ),
        ):
            for i, expected in enumerate(older):
                queue.scheduler.forward_ct = i
                if i == WAITING_PREFIX_REFRESH_INTERVAL - 1:
                    for req in competitors:
                        touch(req)
                self.assertEqual(queue.pop_bootstrapped(), [expected])
                if strategy == "head" and i % WAITING_PREFIX_REFRESH_INTERVAL == 0:
                    touch(queue.queue[0])
            self.assertEqual(queue.queue, targets)
            cache.evict(EvictParams(num_tokens=4 * depth))
            for req in targets:
                self.assertFalse(req.kv.holds_kv or req.kv.holds_mamba)
                self.assertEqual((req.prefix_len, req.metadata_buffer_index), (0, -1))
                req.init_next_round_input(cache, cow_mamba=False)
            return sum(req.prefix_len == 4 for req in targets)

    def test_metadata_backlog_refreshes_more_than_the_changing_head(self):
        for strategy, hits in (("off", 0), ("intake", 0), ("head", 0), ("queue", 36)):
            with self.subTest(strategy=strategy):
                self.assertEqual(self._run_bootstrap_eviction(strategy), hits)

    def test_bootstrap_refresh_respects_budget_priority_and_progress(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        cache = self._make_cache("lru")
        policy = SchedulePolicy("fcfs", cache, False, False, False)
        reqs = [Req(str(i), "", array("q", [i]), SamplingParams()) for i in range(6)]
        ready, promoted, oldest, newest, fake, retracted = reqs
        fake.disagg_kv_sender = Mock(spec=FakeKVSender)
        retracted.is_retracted = True
        bootstrap = [oldest, fake, retracted, newest]
        with patch("sglang.srt.managers.schedule_policy.touch_waiting_prefix") as touch:
            policy.refresh_bootstrap_prefixes(
                bootstrap, [ready] * WAITING_QUEUE_PREFIX_MATCH_MAX, [], 0
            )
            self.assertEqual(policy._next_bootstrap_prefix_refresh, 0)
            for _ in range(100):
                policy.refresh_bootstrap_prefixes([fake, retracted], [ready], [], 0)
            touch.assert_not_called()
            self.assertEqual(policy._waiting_prefix_refresh_calls, 0)
            for _ in range(100):
                policy.refresh_bootstrap_prefixes(
                    bootstrap, [ready, fake], [promoted, fake], 1
                )
            self.assertEqual(
                [c.args[0] for c in touch.call_args_list],
                [newest, oldest, promoted, ready],
            )
            touch.reset_mock()
            policy.refresh_bootstrap_prefixes(
                bootstrap,
                [ready] * (WAITING_QUEUE_PREFIX_MATCH_MAX - 1),
                [],
                1 + WAITING_PREFIX_REFRESH_INTERVAL,
            )
            self.assertEqual(touch.call_count, WAITING_QUEUE_PREFIX_MATCH_MAX)
            self.assertIs(touch.call_args_list[0].args[0], oldest)
            self.assertTrue(all(c.args[0] is ready for c in touch.call_args_list[1:]))

    def test_mru_keeps_plain_order(self):
        # MRU evicts the most recent first, so a refresh would invert its intent.
        self.assertEqual(self._run_and_evict_one_prefix("mru"), [4, 0])


if __name__ == "__main__":
    unittest.main()
