"""Inspect one session of recorded RX chunks offline; never opens hardware."""
import argparse
import json
import struct
from pathlib import Path


def inspect_records(records):
    """Accept JSONL-shaped RX records, retaining bytes and host timestamps.

    A valid checksum is transport evidence, not proof of fresh servo feedback.
    Position interpretation is conditional on the documented CMD96 convention.
    """
    records = list(records)
    chunks, spans = [], []
    port, previous_time, offset = None, -1, 0
    for index, record in enumerate(records):
        current_port = record['port']
        timestamp = record['host_received_ns']
        if not isinstance(current_port, str) or not current_port:
            raise ValueError('Each record needs a nonempty port')
        if port is not None and current_port != port:
            raise ValueError('Do not concatenate different ports or sessions')
        if type(timestamp) is not int or timestamp < previous_time or timestamp < 0:
            raise ValueError('Host monotonic timestamps must be nonnegative and ordered')
        if not isinstance(record['raw_hex'], str):
            raise ValueError('raw_hex must be a string')
        chunk = bytes.fromhex(record['raw_hex'])
        spans.append((offset, offset + len(chunk), index, timestamp))
        offset += len(chunk)
        chunks.append(chunk)
        port, previous_time = current_port, timestamp
    stream = b''.join(chunks)
    events = []

    def emit(kind, start, end, **details):
        sources = [(index, time) for left, right, index, time in spans
                   if left < end and right > start]
        events.append({
            'kind': kind, 'stream_start': start, 'stream_end': end,
            'raw_hex': stream[start:end].hex(),
            'record_indices': [index for index, _ in sources],
            'host_first_received_ns': sources[0][1],
            'host_last_received_ns': sources[-1][1], **details,
        })

    cursor = 0
    while cursor < len(stream):
        header = stream.find(b'\xff\xff', cursor)
        if header < 0:
            # A trailing FF may be the first byte of an unfinished header.
            end = len(stream) - 1 if stream[-1] == 255 else len(stream)
            if end > cursor:
                emit('noise', cursor, end)
            if end < len(stream):
                emit('truncated', end, len(stream))
            break
        if header > cursor:
            emit('noise', cursor, header)
        cursor = header
        if len(stream) - cursor < 4:
            emit('truncated', cursor, len(stream))
            break
        length = stream[cursor + 3]
        if length < 2:
            emit('invalid_length', cursor, cursor + 4)
            cursor += 1
            continue
        end = cursor + 4 + length
        if end > len(stream):
            # After corruption, an overlapping FF FF can claim an impossible
            # remaining length. Only resume at a later complete, valid frame.
            candidate = stream.find(b'\xff\xff', cursor + 1)
            while candidate >= 0:
                if len(stream) - candidate >= 4:
                    size = stream[candidate + 3]
                    stop = candidate + 4 + size
                    if size >= 2 and stop <= len(stream):
                        raw = stream[candidate:stop]
                        if raw[-1] == ((~sum(raw[2:-1])) & 255):
                            break
                candidate = stream.find(b'\xff\xff', candidate + 1)
            if candidate >= 0:
                emit('truncated', cursor, candidate, expected_frame_bytes=4 + length,
                     resynchronization_assumed=True)
                cursor = candidate
                continue
            emit('truncated', cursor, len(stream), expected_frame_bytes=4 + length)
            break
        frame = stream[cursor:end]
        expected = (~sum(frame[2:-1])) & 255
        if frame[-1] != expected:
            emit('invalid_checksum', cursor, end, expected_checksum=expected,
                 received_checksum=frame[-1])
            cursor += 1
            continue
        payload = frame[5:-1]
        details = {'device_id': frame[2], 'command': frame[4],
                   'payload_hex': payload.hex(), 'full_checksum_valid': True}
        if frame[2] == 255 and frame[4] == 96 and len(payload) == 12:
            details['reported_positions_raw'] = list(struct.unpack('<6h', payload))
            details['position_interpretation'] = 'conditional_CMD96_int16_LE_not_freshness_proof'
        emit('frame', cursor, end, **details)
        cursor = end
    return {'scope': 'offline_RX_transport_inspection', 'port': port,
            'source_records': records, 'stream_bytes': len(stream), 'events': events,
            'sensor_freshness_verified': False, 'hardware_accessed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, help='JSONL from one port and continuous session')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.capture.open(encoding='utf-8-sig') as source:
        records = [json.loads(line) for line in source if line.strip()]
    result = inspect_records(records)
    with args.output.open('x', encoding='utf-8') as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
    print(json.dumps({'records': len(records), 'events': len(result['events']),
                      'output': str(args.output), 'hardware_accessed': False}))


if __name__ == '__main__':
    main()
