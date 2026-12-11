"""Topology/configuration checks without loading weights or accessing an A3."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import pd_workers as pd
import probe_handoff


def option(argv, key):
    return argv[argv.index(key) + 1]


class ConfigurationTests(unittest.TestCase):
    def args(self, role):
        return pd.parse_args([role, '--ip', '10.145.22.112' if role == 'prefill' else '10.145.22.113',
                              '--interface', 'lo', '--dry-run'])

    def test_port_check_reports_all_conflicts_and_preserves_their_owners(self):
        with socket.socket() as first, socket.socket() as second:
            first.bind(('127.0.0.1', 0))
            second.bind(('127.0.0.1', 0))
            first.listen()
            second.listen()
            ports = [first.getsockname()[1], second.getsockname()[1]]
            with mock.patch.object(pd, 'role_ports', return_value=ports):
                with self.assertRaises(RuntimeError) as raised:
                    pd.check_ports_available(self.args('prefill'))
            for port in ports:
                self.assertIn(f'TCP {port}', str(raised.exception))
                with socket.create_connection(('127.0.0.1', port), timeout=1):
                    pass
            self.assertIn('before launching workers', str(raised.exception))

    def test_custom_kv_base_is_used_by_precheck_and_every_rank_without_changing_decode(self):
        args = pd.parse_args(['prefill', '--ip', '10.145.22.112', '--interface', 'lo',
                              '--kv-base-port', '31000', '--dry-run'])
        ports = pd.role_ports(args)
        self.assertTrue(set(range(31000, 31016)).issubset(ports))
        self.assertTrue(set(range(30000, 30016)).isdisjoint(ports))
        for rank in range(4):
            argv, _, _ = pd.rank_config(args, rank, Path('/tmp/custom-kv'), 'topic')
            self.assertEqual(json.loads(option(argv, '--kv-transfer-config'))['kv_port'], 31000)
        self.assertEqual(pd.configured_bases(self.args('decode'))[0], 30100)

    def test_custom_kv_range_must_fit_tcp_ports_and_not_overlap_other_role_ports(self):
        for base in ('0', '65530', '23500'):
            with self.subTest(base=base), mock.patch('sys.stderr'), self.assertRaises(SystemExit):
                pd.parse_args(['prefill', '--ip', '10.145.22.112', '--interface', 'lo',
                               '--kv-base-port', base, '--dry-run'])

    def test_each_role_uses_exactly_sixteen_nonoverlapping_devices(self):
        for role in ('prefill', 'decode'):
            args = self.args(role)
            dp, pcp = pd.topology(role)
            devices = []
            http = []
            grpc = []
            for rank in range(dp):
                command, environment, _ = pd.rank_config(args, rank, Path('/tmp/fixture'), 'topic')
                devices += list(map(int, environment['ASCEND_RT_VISIBLE_DEVICES'].split(',')))
                self.assertEqual(option(command, '--data-parallel-size'), str(dp))
                self.assertEqual(option(command, '--data-parallel-size-local'), '1')
                self.assertEqual(option(command, '--data-parallel-rank'), str(rank))
                self.assertEqual(option(command, '--prefill-context-parallel-size'), str(pcp))
                self.assertEqual(option(command, '--tensor-parallel-size'), '1')
                self.assertEqual(option(command, '--data-parallel-address'), args.ip)
                http.append(option(command, '--port'))
                grpc.append(option(command, '--grpc-port'))
            self.assertEqual(devices, list(range(16)))
            self.assertEqual(len(set(http)), dp)
            self.assertEqual(len(set(grpc)), dp)
            self.assertFalse(set(http) & set(grpc))

    def test_connector_layout_is_identical_but_roles_and_scheduler_settings_differ(self):
        p, _, _ = pd.rank_config(self.args('prefill'), 0, Path('/tmp/p'), 'p')
        d, _, _ = pd.rank_config(self.args('decode'), 0, Path('/tmp/d'), 'd')
        pc = json.loads(option(p, '--kv-transfer-config'))
        dc = json.loads(option(d, '--kv-transfer-config'))
        self.assertEqual(pc['kv_connector'], 'MooncakeHybridConnector')
        self.assertEqual(pc['kv_connector_extra_config'], dc['kv_connector_extra_config'])
        self.assertEqual(pc['kv_connector_extra_config']['prefill'], {'dp_size':4,'tp_size':1})
        self.assertEqual(pc['kv_role'], 'kv_producer')
        self.assertEqual(dc['kv_role'], 'kv_consumer')
        self.assertIn('--swa-bounded-replay', p)
        self.assertIn('--no-swa-bounded-replay', d)
        self.assertIn('--enable-prefix-caching', p)
        self.assertIn('--no-enable-prefix-caching', d)
        self.assertIn('--enable-prefill-progress', p)
        self.assertIn('--enable-prefill-progress', d)
        self.assertEqual(option(p, '--max-num-batched-tokens'), '8192')
        self.assertEqual(option(d, '--max-num-batched-tokens'), '512')

    def test_dry_run_generates_four_prefill_and_sixteen_decode_commands(self):
        with tempfile.TemporaryDirectory() as temporary:
            for role, count in (('prefill',4),('decode',16)):
                self.assertEqual(pd.main([role, '--ip','10.145.22.112', '--interface','lo',
                                          '--dry-run','--output-root',temporary]), 0)
                directory = Path((Path(temporary) / f'latest-{role}.txt').read_text().strip())
                self.assertEqual(len(list(directory.glob('rank-*-command.json'))), count)
                self.assertFalse(list(directory.glob('rank-*.log')))
                plan = json.loads((directory/'plan.json').read_text())
                self.assertEqual(plan['max_model_len'],1048576)

    @unittest.skipUnless(sys.platform=='linux','Linux sessions required')
    def test_stop_cleans_owned_group_and_leaves_unrelated_process_alive(self):
        child = subprocess.Popen([sys.executable,'-c','import time; time.sleep(300)'], start_new_session=True)
        other = subprocess.Popen([sys.executable,'-c','import time; time.sleep(300)'], start_new_session=True)
        try:
            time.sleep(0.1)
            pd.stop([(0,child)],grace_seconds=1)
            self.assertIsNotNone(child.poll())
            self.assertIsNone(other.poll())
            self.assertFalse(pd.live_groups({child.pid}))
        finally:
            for process in (child,other):
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)


class HandoffTests(unittest.TestCase):
    def test_real_hybrid_shape_is_reported_without_inventing_v2_lease_fields(self):
        handoff={'do_remote_prefill':True, 'do_remote_decode':False, 'remote_block_ids':[[1]],
                 'remote_engine_id':'p-engine', 'remote_request_id':'p-request',
                 'remote_host':'10.145.22.112', 'remote_port':30000, 'remote_pcp_size':4,
                 'num_prompt_blocks':1}
        report=probe_handoff.describe_handoff(handoff)
        self.assertEqual(report['missing_hybrid_fields'],[])
        self.assertEqual(report['personal_named_mooncake_v2_extra_fields_present'],
                         {'remote_num_prompt_tokens':False,'remote_kv_lease_duration':False})

    def test_no_handoff_stops_before_requesting_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'probe'
            with mock.patch.object(sys,'argv',['probe_handoff.py','--output',str(output)]), \
                    mock.patch.object(probe_handoff,'post',return_value={'choices':[{}]}) as post:
                with self.assertRaisesRegex(RuntimeError,'no kv_transfer_params'):
                    probe_handoff.main()
            self.assertEqual(post.call_count,1)
            self.assertTrue((output/'prefill-response.json').is_file())


if __name__=='__main__':
    unittest.main()
