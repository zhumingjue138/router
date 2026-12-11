#!/usr/bin/env python3
"""Inspect this role's local TCP ports without starting or stopping workers."""
import argparse
import shlex
import socket

import pd_workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('prefill', 'decode'))
    parser.add_argument('--kv-base-port', type=int)
    args = parser.parse_args()
    ip = '10.145.22.112' if args.role == 'prefill' else '10.145.22.113'
    options = [args.role, '--ip', ip, '--interface', 'lo', '--dry-run']
    if args.kv_base_port is not None:
        options += ['--kv-base-port', str(args.kv_base_port)]
    config = pd_workers.parse_args(options)
    conflicts = set()
    for port in pd_workers.role_ports(config):
        try:
            with socket.socket() as sock:
                sock.bind(('0.0.0.0', port))
        except OSError as error:
            conflicts.add(port)
            print(f'UNAVAILABLE TCP {port}: {error}', flush=True)
    if not conflicts:
        print('All configured local TCP ports are currently available.')
        return
    try:
        import psutil
    except ImportError as error:
        print(f'Cannot query owners here: {error}. Inspect the printed ports from the host.')
        return
    try:
        connections = psutil.net_connections(kind='tcp')
    except (psutil.Error, OSError) as error:
        print(f'Cannot query owners here: {error}. Inspect the printed ports from the host.')
        return
    seen = set()
    for connection in connections:
        if not connection.laddr or connection.laddr.port not in conflicts:
            continue
        identity = (connection.laddr.port, connection.status, connection.pid)
        if identity in seen:
            continue
        seen.add(identity)
        command = '<PID not visible; inspect from the host>'
        if connection.pid is not None:
            try:
                command = shlex.join(psutil.Process(connection.pid).cmdline())
            except psutil.Error as error:
                command = str(error)
        print(f'port={connection.laddr.port} status={connection.status} pid={connection.pid} command={command}')
    print('No processes were stopped. Network sockets may belong to another container or a host service.')


if __name__ == '__main__':
    main()
