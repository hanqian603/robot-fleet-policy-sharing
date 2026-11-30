"""One fixed CMD96 query to the physically identified COM10 leader only."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import serial
from serial.tools.list_ports import comports

from nexarm_capture import inspect_records
from passive_serial_capture import start_watchdog

QUERY = bytes.fromhex('ffffff02609e')


def validate_leader(devices):
    matches = [p for p in devices if p.device.upper() == 'COM10']
    if len(matches) != 1:
        raise ValueError('Expected exactly one COM10 leader')
    p = matches[0]
    if (p.vid, p.pid, p.location) != (0x1A86, 0x7523, '1-2.2'):
        raise ValueError('Leader USB identity/location changed; stop and reidentify')
    return p


def exchange_once(port, rx_log, tx_log, seconds=2):
    tx_log.write(json.dumps({'event': 'write_started', 'raw_hex': QUERY.hex(),
                             'host_started_ns': time.monotonic_ns()}) + '\n')
    tx_log.flush()
    count = port.write(QUERY)
    tx_log.write(json.dumps({'event': 'write_returned', 'written_bytes': count,
                             'host_completed_ns': time.monotonic_ns()}) + '\n')
    tx_log.flush()
    if count != len(QUERY):
        raise IOError(f'Partial query write: {count}/{len(QUERY)}; no retry')
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        raw = port.read(4096)
        received = time.monotonic_ns()
        if raw:
            rx_log.write(json.dumps({'port': port.port, 'host_received_ns': received,
                                      'raw_hex': raw.hex(), 'source': 'hardware_rx'}) + '\n')
            rx_log.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    device = validate_leader(comports())
    folder = args.output_root / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ-COM10')
    folder.mkdir(parents=True, exist_ok=False)
    report = {'port': 'COM10', 'device_hwid': device.hwid, 'baudrate': 1000000,
              'query_hex': QUERY.hex(), 'receive_seconds': 2,
              'utc_started': datetime.now(timezone.utc).isoformat(),
              'sensor_freshness_verified': False, 'stage': 'prepared',
              'control_line_transients_excluded': False}
    port = serial.Serial(port=None, baudrate=1000000, timeout=0.05, write_timeout=0.05,
                         xonxoff=False, rtscts=False, dsrdtr=False)
    port.dtr = False
    port.rts = False
    port.port = 'COM10'
    watchdog = start_watchdog(12, folder, report)
    try:
        report['stage'] = 'opening_port'
        print('COM10: opening_port', flush=True)
        port.open()
        with (folder / 'rx.jsonl').open('x', encoding='utf-8') as rx, \
                (folder / 'tx.jsonl').open('x', encoding='utf-8') as tx:
            report['stage'] = 'single_query_and_receive'
            print('COM10: single_query_and_receive', flush=True)
            exchange_once(port, rx, tx)
        records = [json.loads(line) for line in (folder / 'rx.jsonl').read_text().splitlines()]
        inspection = inspect_records(records)
        (folder / 'offline-inspection.json').write_text(
            json.dumps(inspection, indent=2), encoding='utf-8')
        replies = [e for e in inspection['events'] if 'reported_positions_raw' in e]
        report.update(received_bytes=inspection['stream_bytes'], records=len(records),
                      candidate_positions_raw=[e['reported_positions_raw'] for e in replies],
                      status='full_checksum_position_reply_received' if replies else 'no_full_checksum_position_reply')
    except Exception as error:
        report.update(status='query_error', error=repr(error))
        raise
    finally:
        try:
            report['stage'] = 'closing_port'
            if port.is_open:
                port.close()
            report['stage'] = 'closed'
        finally:
            (folder / 'query-summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps({'folder': str(folder), **report}, indent=2), flush=True)
            watchdog.cancel()
    return 0 if replies else 2


if __name__ == '__main__':
    raise SystemExit(main())
