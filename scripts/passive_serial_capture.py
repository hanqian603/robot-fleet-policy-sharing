"""Receive serial bytes only; opening a port can still affect some boards."""
import argparse
import faulthandler
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import serial
from serial.tools.list_ports import comports


def start_watchdog(seconds, folder, report):
    def abort():
        report['status'] = 'hard_timeout'
        try:
            with (folder / 'blocked-stack.txt').open('w', encoding='utf-8') as trace:
                faulthandler.dump_traceback(file=trace, all_threads=True)
            (folder / 'capture-summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print('TIMEOUT: ' + json.dumps(report), flush=True)
        finally:
            # Do not wait for a potentially blocked serial close in this process.
            os._exit(124)
    timer = threading.Timer(seconds, abort)
    timer.daemon = True
    timer.start()
    return timer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port')
    parser.add_argument('--seconds', type=float, default=5)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= 30:
        parser.error('seconds must be greater than zero and at most 30')
    devices = [p for p in comports() if p.device.upper() == args.port.upper()]
    if len(devices) != 1 or (devices[0].vid, devices[0].pid) != (0x1A86, 0x7523):
        parser.error('Expected a currently connected CH340 device')
    device = devices[0]
    folder = args.output_root / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + args.port)
    folder.mkdir(parents=True, exist_ok=False)
    report = {
        'port': args.port, 'baudrate': 1_000_000, 'requested_seconds': args.seconds,
        'source': 'hardware_rx', 'device_hwid': device.hwid,
        'utc_started': datetime.now(timezone.utc).isoformat(),
        'dtr_requested': False, 'rts_requested': False,
        'control_line_transients_excluded': False,
        'application_command_bytes_sent': 0, 'records': 0, 'received_bytes': 0,
        'timestamp_semantics': 'host monotonic receive time; not sensor acquisition time',
        'stage': 'prepared',
    }

    def stage(name):
        report['stage'] = name
        (folder / 'capture-progress.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'{args.port}: {name}', flush=True)

    port = serial.Serial(port=None, baudrate=1_000_000, timeout=0.05,
                         write_timeout=0.05, xonxoff=False, rtscts=False, dsrdtr=False)
    # Configure line levels before open; USB driver transients remain possible.
    port.dtr = False
    port.rts = False
    port.port = args.port
    started = time.monotonic()
    watchdog = start_watchdog(args.seconds + 10, folder, report)
    try:
        with (folder / 'rx.jsonl').open('x', encoding='utf-8') as log:
            stage('opening_port')
            port.open()
            stage('receiving')
            deadline = time.monotonic() + args.seconds
            while time.monotonic() < deadline:
                report['stage'] = 'checking_receive_buffer'
                count = min(max(port.in_waiting, 1), 4096)
                report['stage'] = 'reading_bytes'
                raw = port.read(count)
                received = time.monotonic_ns()
                if raw:
                    log.write(json.dumps({'port': args.port, 'host_received_ns': received,
                                          'raw_hex': raw.hex(), 'source': 'hardware_rx'}) + '\n')
                    log.flush()
                    report['records'] += 1
                    report['received_bytes'] += len(raw)
        report['status'] = 'completed_passive_receive'
    except Exception as error:
        report['status'] = 'capture_error'
        report['error'] = repr(error)
        raise
    finally:
        try:
            if port.is_open:
                stage('closing_port')
                port.close()
        finally:
            report['elapsed_seconds'] = time.monotonic() - started
            (folder / 'capture-summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps({'folder': str(folder), **report}, indent=2), flush=True)
            watchdog.cancel()


if __name__ == '__main__':
    main()
