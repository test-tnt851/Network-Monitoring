"""ThreatLens: OSPFv2 control-plane feature extraction.
Classify fixed-duration, capture-level routing observation windows, not routers.
IPv4 protocol 89 only. No TCP flags, addresses or router IDs are ML inputs.
"""
from collections import Counter, defaultdict
import ipaddress
import hashlib
import statistics
import struct
import numpy as np
import pandas as pd
from pcap_processor import capture_packets, ip_offset, stamp, MAGICS, MAX_CAPTURE_BYTES, MAX_PACKETS, MAX_FLOWS

WINDOW_SECONDS = 10
WINDOW_US = WINDOW_SECONDS * 1_000_000
FEATURES = ["OSPF Packet Count", "Unique Router Count", "Hello Count", "DBD Count", "LS Request Count", "LS Update Count", "LS Ack Count", "OSPF Bytes", "OSPF Length Mean", "OSPF Length Std", "OSPF IAT Mean (s)", "OSPF IAT Std (s)", "Hello Neighbor Mean", "Hello Neighbor Max", "Advertised LSA Count", "Unique Area Count", "Hello Interval Mean (s)", "Dead Interval Mean (s)",
    "Hello Interval Changes", "Dead Interval Changes", "Hello Neighbor Set Changes", "Router LSA Count", "Network LSA Count",
    "Unique LSA Count", "LSA Sequence Changes", "LSA Sequence Decreases", "LSA Body Changes", "Same Sequence Body Changes", "Router LSA Metric Mean", "Router LSA Metric Changes"]
METADATA = ["Timestamp", "End Timestamp", "Protocol", "Packet Count", "Wire Bytes", "Router IDs", "Router Source IPs", "OSPF Area IDs", "Destination IPs", "Extraction Note", "Complete Window"]

def ipv4(b):
    return str(ipaddress.IPv4Address(b))

def parse_ospf(frame, link):
    """Return (recognized_protocol_89, parsed_record). Invalid/unsupported records are not imputed."""
    loc = ip_offset(frame, link)
    if loc is None: return False, None
    off, ethertype = loc
    ip = frame[off:]
    if ethertype != 0x800 or len(ip) < 20 or ip[0] >> 4 != 4 or ip[9] != 89:
        return False, None
    ihl = (ip[0] & 15) * 4
    ip_len = int.from_bytes(ip[2:4], 'big')
    if ihl < 20 or ip_len < ihl + 24 or len(ip) < ip_len or int.from_bytes(ip[6:8], 'big') & 0x3fff:
        return True, None
    ospf = ip[ihl:ip_len]
    length = int.from_bytes(ospf[2:4], 'big')
    typ = ospf[1]
    if ospf[0] != 2 or typ not in range(1, 6) or not 24 <= length <= len(ospf):
        return True, None
    body = ospf[24:length]
    neighbor_count = None
    hello_interval = dead_interval = None
    neighbor_ids = None
    lsas = []
    lsa_count = 0
    if typ == 1:
        if len(body) < 20 or (len(body)-20) % 4: return True, None
        neighbor_count = (len(body)-20)//4
        hello_interval = int.from_bytes(body[4:6], 'big')
        dead_interval = int.from_bytes(body[8:12], 'big')
        neighbor_ids = frozenset(body[i:i+4] for i in range(20,len(body),4))
    elif typ == 2:
        if len(body) < 8 or (len(body)-8) % 20: return True, None
    elif typ == 3:
        if len(body) % 12: return True, None
    elif typ == 4:
        if len(body) < 4: return True, None
        declared = int.from_bytes(body[:4], 'big'); pos = 4
        # Parse actual LSA lengths rather than trusting header count.
        while pos < len(body):
            if pos+20 > len(body): return True, None
            n = int.from_bytes(body[pos+18:pos+20], 'big')
            if n < 20 or pos+n > len(body): return True, None
            lsa = body[pos:pos+n]
            lsa_type = lsa[3]
            lsa_body = lsa[20:]
            metrics = {}
            if lsa_type == 1:
                # Router-LSA: flags, reserved byte, link count, then link descriptions.
                if len(lsa_body) < 4: return True, None
                link_count = int.from_bytes(lsa_body[2:4], 'big')
                j = 4
                for _ in range(link_count):
                    if j+12 > len(lsa_body): return True, None
                    desc=lsa_body[j:j+12]; tos=desc[9]
                    if j+12+4*tos > len(lsa_body): return True, None
                    # Ignore optional legacy TOS metric values; compare base metric only.
                    metrics[(desc[:8],desc[8])] = int.from_bytes(desc[10:12], 'big')
                    j += 12+4*tos
                if j != len(lsa_body): return True,None
            lsas.append({'key': (lsa_type,lsa[4:8],lsa[8:12]),
                         'sequence': struct.unpack('!i', lsa[12:16])[0],
                         'digest':hashlib.sha256(lsa_body).digest(), 'metrics':metrics, 'type':lsa_type})
            lsa_count += 1; pos += n
        if lsa_count != declared: return True, None
    elif typ == 5 and len(body) % 20:
        return True, None
    return True, {"source": ipv4(ip[12:16]), "destination": ipv4(ip[16:20]), "router": ipv4(ospf[4:8]), "area": ipv4(ospf[8:12]), "type": typ, "length": length, "neighbors": neighbor_count, "lsas": lsa_count,"lsa_records":lsas,"hello_interval":hello_interval,"dead_interval":dead_interval,"neighbor_ids":neighbor_ids}

def extract_ospf(data):
    if len(data) > MAX_CAPTURE_BYTES or data[:4] not in MAGICS:
        raise ValueError("Unsupported or oversized capture. Select PCAP/PCAPNG up to 200 MB.")
    rows = []; records = []; malformed = []; total = truncated = disorder = other = 0
    first = last = prev = None
    for ts, link, frame, wire in capture_packets(data):
        total += 1
        if total > MAX_PACKETS: raise ValueError("Capture exceeds packet limit; split it into smaller captures.")
        stamp(ts)
        first = ts if first is None else min(first, ts)
        last = ts if last is None else max(last, ts)
        if prev is not None and ts < prev: disorder += 1
        prev = ts; truncated += int(wire > len(frame))
        is_ospf, rec = parse_ospf(frame, link)
        if not is_ospf: other += 1; continue
        if rec is None: malformed.append(ts); continue
        rec.update(ts=ts, wire=wire); records.append(rec)
    if not records:
        raise ValueError("No supported, complete IPv4 OSPFv2 packets found. TCP/UDP traffic is not an OSPF model input.")
    buckets = defaultdict(list); invalid = Counter()
    for rec in records: buckets[(rec['ts']-first)//WINDOW_US].append(rec)
    for ts in malformed: invalid[(ts-first)//WINDOW_US] += 1
    if len(buckets) > MAX_FLOWS: raise ValueError("Too many observation windows.")
    prior_hello = {}; prior_lsa = {}
    for k in sorted(buckets):
        entries = sorted(buckets[k], key=lambda x:x['ts']); start = first+k*WINDOW_US; end = start+WINDOW_US
        complete = last >= end
        counts = Counter(r['type'] for r in entries); lengths=[r['length'] for r in entries]; times=[r['ts'] for r in entries]
        gaps=[(b-a)/1e6 for a,b in zip(times,times[1:])]; hellos=[r['neighbors'] for r in entries if r['neighbors'] is not None]
        row={"OSPF Packet Count":len(entries), "Unique Router Count":len({r['router'] for r in entries}),
             "Hello Count":counts[1], "DBD Count":counts[2], "LS Request Count":counts[3], "LS Update Count":counts[4], "LS Ack Count":counts[5],
             "OSPF Bytes":sum(lengths), "OSPF Length Mean":statistics.mean(lengths), "OSPF Length Std":statistics.stdev(lengths) if len(lengths)>1 else 0,
             "OSPF IAT Mean (s)":statistics.mean(gaps) if gaps else 0, "OSPF IAT Std (s)":statistics.stdev(gaps) if len(gaps)>1 else 0,
             "Hello Neighbor Mean":statistics.mean(hellos) if hellos else 0, "Hello Neighbor Max":max(hellos,default=0), "Advertised LSA Count":sum(r['lsas'] for r in entries)}
        # Compare decoded fields only against earlier observations of the same identity within this capture.
        # IDs and hashes are retained transiently for comparison; none are used as model inputs.
        hello_intervals=[]; dead_intervals=[]; lsa_keys=set(); metric_values=[]; events=Counter()
        for rec in entries:
            if rec['type']==1:
                hkey=(rec['area'],rec['router'],rec['source'])
                curr=(rec['hello_interval'],rec['dead_interval'],rec['neighbor_ids'])
                hello_intervals.append(curr[0]);dead_intervals.append(curr[1])
                if hkey in prior_hello:
                    old=prior_hello[hkey]
                    for idx,name in enumerate(('Hello Interval Changes','Dead Interval Changes','Hello Neighbor Set Changes')):
                        events[name] += int(curr[idx] != old[idx])
                prior_hello[hkey]=curr
            for lsa in rec['lsa_records']:
                lkey=(rec['area'],*lsa['key']);lsa_keys.add(lkey)
                events['Router LSA Count']+=int(lsa['type']==1)
                events['Network LSA Count']+=int(lsa['type']==2)
                metric_values.extend(lsa['metrics'].values())
                if lkey in prior_lsa:
                    old=prior_lsa[lkey]
                    seq_changed=lsa['sequence']!=old['sequence'];body_changed=lsa['digest']!=old['digest']
                    events['LSA Sequence Changes']+=int(seq_changed)
                    events['LSA Sequence Decreases']+=int(lsa['sequence']<old['sequence'])
                    events['LSA Body Changes']+=int(body_changed)
                    events['Same Sequence Body Changes']+=int(body_changed and not seq_changed)
                    events['Router LSA Metric Changes']+=sum(lsa['metrics'][link]!=old['metrics'][link] for link in lsa['metrics'].keys() & old['metrics'].keys())
                prior_lsa[lkey]=lsa
        row.update({'Unique Area Count':len({r['area'] for r in entries}),'Hello Interval Mean (s)':statistics.mean(hello_intervals) if hello_intervals else 0,'Dead Interval Mean (s)':statistics.mean(dead_intervals) if dead_intervals else 0,'Unique LSA Count':len(lsa_keys),'Router LSA Metric Mean':statistics.mean(metric_values) if metric_values else 0})
        for name in ('Hello Interval Changes','Dead Interval Changes','Hello Neighbor Set Changes','Router LSA Count','Network LSA Count','LSA Sequence Changes','LSA Sequence Decreases','LSA Body Changes','Same Sequence Body Changes','Router LSA Metric Changes'):
            row[name]=events[name]
        eligible = complete and invalid[k] == 0
        row.update({"Timestamp":stamp(start),"End Timestamp":stamp(min(end,last)),"Protocol":"OSPF", "Packet Count":len(entries),"Wire Bytes":sum(r['wire'] for r in entries),
                    "Router IDs":', '.join(sorted({r['router'] for r in entries})),"Router Source IPs":', '.join(sorted({r['source'] for r in entries})),"OSPF Area IDs":', '.join(sorted({r['area'] for r in entries})),"Destination IPs":', '.join(sorted({r['destination'] for r in entries})),
                    "Complete Window":complete,"Extraction Note":"Eligible 10-second window" if eligible else ("Partial final window; tracking only" if not complete else "Malformed OSPF in window; tracking only")})
        rows.append(row)
    df = pd.DataFrame(rows, columns=FEATURES+METADATA)
    valid=df["Complete Window"] & df["Extraction Note"].eq("Eligible 10-second window")
    stats={"feature_pipeline":"ospf_direct", "analysis_unit":"10-second OSPF observation windows", "packets_total":total,"packets_tracked":len(records),"packets_skipped":other+len(malformed),"non_ospf_packets":other,"invalid_ospf_packets":len(malformed), "truncated_packets":truncated,"out_of_order_packets":disorder,"flows_extracted":len(df),"eligible_flows":int(valid.sum()),"capture_start":stamp(first),"capture_end":stamp(last)}
    return df, stats

def prepare_ospf_features(df):
    missing=[f for f in FEATURES if f not in df];
    if missing: raise ValueError('Missing OSPF window features: '+', '.join(missing))
    x=df[FEATURES].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    valid=x.notna().all(axis=1) & x.ge(0).all(axis=1) & x['OSPF Packet Count'].gt(0) & x['Unique Router Count'].gt(0)
    valid &= x[['Hello Count','DBD Count','LS Request Count','LS Update Count','LS Ack Count']].sum(axis=1).eq(x['OSPF Packet Count'])
    valid &= x['Unique Router Count'].le(x['OSPF Packet Count'])
    if 'Complete Window' in df: valid &= df['Complete Window'].astype(str).str.lower().eq('true')
    if 'Extraction Note' in df: valid &= df['Extraction Note'].eq('Eligible 10-second window')
    return x.loc[valid].copy()
