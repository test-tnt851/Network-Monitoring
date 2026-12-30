"""Offline, bounded PCAP/PCAPNG to bidirectional flow conversion.

The model is trained and tested with this same PCAP feature extractor.
CICFlowMeter CSV feature semantics may differ; CSV transfer is unvalidated.
No packet payload is retained or exported.
"""
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import ipaddress
import struct
import statistics

import pandas as pd

BASE_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s",
    "SYN Flag Count", "ACK Flag Count", "RST Flag Count", "FIN Flag Count",
    "Flow IAT Mean", "Flow IAT Std",
]
DERIVED_FEATURES = [
    "SYN Flag Ratio", "Backward-to-Forward Packet Ratio", "ACK Flag Ratio",
]
FEATURES = BASE_FEATURES + DERIVED_FEATURES
# The independent CICIDS2017 model contract (original training column order).
CICIDS_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean", "Packet Length Std",
    "Max Packet Length", "Min Packet Length", "Flow IAT Mean", "Flow IAT Std",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
]


def prepare_model_features(df):
    """Apply identical feature definitions to extracted flows and CSV input.
    CIC-style CSV flag semantics must match this extractor for reliable inference.
    Rows with undefined or invalid feature values are left unclassified.
    """
    import numpy as np
    df = df.copy()
    missing = [f for f in BASE_FEATURES if f not in df.columns]
    if missing:
        raise ValueError("Missing required base features: " + ", ".join(missing))
    data = df[BASE_FEATURES].apply(pd.to_numeric,errors="coerce")
    data = data.replace([np.inf,-np.inf],np.nan)
    fwd, bwd = data["Total Fwd Packets"], data["Total Backward Packets"]
    total = fwd+bwd
    data["SYN Flag Ratio"] = data["SYN Flag Count"]/total.where(total>0)
    data["Backward-to-Forward Packet Ratio"] = bwd/fwd.where(fwd>0)
    data["ACK Flag Ratio"] = data["ACK Flag Count"]/total.where(total>0)
    valid = (data[BASE_FEATURES]>=0).all(axis=1) & (data["Flow Duration"]>0) & (total>=2) & (fwd>=1)
    # Only IPv4 TCP flows are supported by this provisional TCP-trained model.
    # CSVs may omit protocol; the caller warns that such inputs are unverified.
    if "Protocol" in df:
        protocol = df["Protocol"]
        valid &= protocol.astype(str).str.strip().str.casefold().eq("tcp") | pd.to_numeric(protocol,errors="coerce").eq(6)
    for flag in ["SYN Flag Count","ACK Flag Count","RST Flag Count","FIN Flag Count"]:
        valid &= data[flag].le(total)
    return data[FEATURES].where(valid,axis=0)

TRACK_COLUMNS = [
    "Timestamp", "End Timestamp", "Source IP", "Source Port", "Destination IP",
    "Destination Port", "Protocol", "Packet Count", "Payload Bytes",
    "Wire Bytes", "SYN Packets", "SYN-ACK Packets", "RST Packets", "Flow Duration", "Extraction Note",
]
MAX_CAPTURE_BYTES = 200 * 1024 * 1024
# Separate resource guards for very dense captures on Streamlit Cloud.
MAX_PACKETS = 1_000_000
MAX_FLOWS = 50_000
FLOW_TIMEOUT_US = 120_000_000
MYT = timezone(timedelta(hours=8))
MAGICS = {b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4", b"\x4d\x3c\xb2\xa1",
          b"\xa1\xb2\x3c\x4d", b"\x0a\x0d\x0d\x0a"}
PROTO_NAMES = {1: "ICMP", 6: "TCP", 17: "UDP", 58: "ICMPv6", 89: "OSPF"}


def stamp(us):
    return datetime.fromtimestamp(us / 1_000_000, tz=MYT).isoformat(timespec="microseconds")


@dataclass
class Flow:
    src: str
    sport: int | None
    dst: str
    dport: int | None
    proto: int
    first: int
    last: int
    eligible: bool
    note: str
    times: list = field(default_factory=list)
    lengths: list = field(default_factory=list)
    forward: list = field(default_factory=list)
    backward: list = field(default_factory=list)
    wire_bytes: int = 0
    syn_count: int = 0
    synack_count: int = 0
    rst_count: int = 0
    all_syn_count: int = 0
    ack_count: int = 0
    all_fin_count: int = 0
    fins: set = field(default_factory=set)

    def add(self, ts, size, wire, src, sport, flags):
        forward = (src, sport) == (self.src, self.sport)
        self.times.append(ts)
        self.first = min(self.first, ts)
        self.last = max(self.last, ts)
        self.wire_bytes += wire
        if self.proto == 6:
            self.syn_count += int(bool(flags & 2) and not bool(flags & 16))
            self.synack_count += int(bool(flags & 2) and bool(flags & 16))
            self.rst_count += int(bool(flags & 4))
            self.all_syn_count += int(bool(flags & 2))
            self.ack_count += int(bool(flags & 16))
            self.all_fin_count += int(bool(flags & 1))
        if size is not None:
            self.lengths.append(size)
            (self.forward if forward else self.backward).append(size)
        if flags & 1:
            self.fins.add(forward)
        return bool(flags & 4 or len(self.fins) == 2)

    def tracking_row(self):
        duration = self.last - self.first
        n = len(self.times)
        return {
            "Timestamp": stamp(self.first), "End Timestamp": stamp(self.last),
            "Source IP": self.src, "Source Port": self.sport,
            "Destination IP": self.dst, "Destination Port": self.dport,
            "Protocol": PROTO_NAMES.get(self.proto, f"IP {self.proto}"),
            "Packet Count": n, "Payload Bytes": sum(self.lengths) if self.eligible else None,
            "Wire Bytes": self.wire_bytes, "SYN Packets":self.syn_count,
            "SYN-ACK Packets":self.synack_count, "RST Packets":self.rst_count, "Flow Duration": duration,
            "Extraction Note": self.note,
        }
    def row(self):
        duration = self.last - self.first
        n = len(self.times)
        r = dict.fromkeys(FEATURES, float("nan"))
        r.update(self.tracking_row())
        if not self.eligible:
            return r
        if self.proto != 6:
            r["Extraction Note"] = "UDP flow (tracking only; model trained on TCP)"
            return r
        if n < 2 or duration <= 0:
            r["Extraction Note"] = "Single packet / zero-duration flow"
            return r
        if len(self.lengths) != n:
            r["Extraction Note"] = "Missing or malformed transport header"
            return r
        ordered = sorted(self.times)
        iats = [b-a for a,b in zip(ordered, ordered[1:])]
        fbytes, bbytes = sum(self.forward), sum(self.backward)
        r.update({
            "Total Fwd Packets": len(self.forward), "Total Backward Packets": len(self.backward),
            "Total Length of Fwd Packets": fbytes, "Total Length of Bwd Packets": bbytes,
            "Flow Bytes/s": (fbytes+bbytes)*1_000_000/duration,
            "Flow Packets/s": n*1_000_000/duration,
            "Fwd Packets/s":len(self.forward)*1_000_000/duration,
            "Bwd Packets/s":len(self.backward)*1_000_000/duration,
            "SYN Flag Count":self.all_syn_count,
            "ACK Flag Count":self.ack_count,
            "RST Flag Count":self.rst_count,
            "FIN Flag Count":self.all_fin_count,
            "Flow IAT Mean": statistics.mean(iats),
            "Flow IAT Std": statistics.stdev(iats) if len(iats)>1 else 0.0,
            "Extraction Note": "Eligible for experimental model prediction",
        })
        return r


@dataclass
class CicidsFlow(Flow):
    """Experimental raw-capture reconstruction of the 15 legacy CICIDS features.

    Separate from OSPF inference. Uses payload lengths, microsecond timestamps,
    first-observed direction, legacy single-FIN termination, and the original
    CICFlowMeter's duplicated first-packet sample for aggregate length statistics.
    Exact equivalence to the 2017 exporter has not been established.
    """
    def add(self, ts, size, wire, src, sport, flags):
        super().add(ts, size, wire, src, sport, flags)
        # Original CICIDS2017 flow termination differs from the OSPF pipeline.
        # RST alone was not a flow terminator in the original exporter.
        return self.proto == 6 and bool(flags & 1)

    def row(self):
        r = dict.fromkeys(CICIDS_FEATURES, float("nan"))
        r.update(self.tracking_row())
        n = len(self.times)
        if not self.eligible or self.proto not in (6, 17):
            return r
        duration = self.times[-1] - self.times[0]
        if n < 2 or duration <= 0:
            r["Extraction Note"] = "Single packet / zero-duration flow"
            return r
        if len(self.lengths) != n:
            r["Extraction Note"] = "Missing or malformed transport header"
            return r
        iats = [b-a for a,b in zip(self.times, self.times[1:])]
        if any(iat < 0 for iat in iats):
            r["Extraction Note"] = "Out-of-order flow timestamps (tracking only)"
            return r
        fbytes, bbytes = sum(self.forward), sum(self.backward)
        # Original BasicFlow.firstPacket() counted the first payload length
        # twice in aggregate length statistics, but not in packet or byte totals.
        lengths = [self.lengths[0], *self.lengths]
        r.update({
            "Flow Duration": duration,
            "Total Fwd Packets": len(self.forward),
            "Total Backward Packets": len(self.backward),
            "Total Length of Fwd Packets": fbytes,
            "Total Length of Bwd Packets": bbytes,
            "Flow Bytes/s": (fbytes+bbytes)*1_000_000/duration,
            "Flow Packets/s": n*1_000_000/duration,
            "Packet Length Mean": statistics.mean(lengths),
            "Packet Length Std": statistics.stdev(lengths),
            "Max Packet Length": max(lengths),
            "Min Packet Length": min(lengths),
            "Flow IAT Mean": statistics.mean(iats),
            "Flow IAT Std": statistics.stdev(iats) if len(iats)>1 else 0.0,
            "Fwd Packet Length Mean": statistics.mean(self.forward) if self.forward else 0.0,
            "Bwd Packet Length Mean": statistics.mean(self.backward) if self.backward else 0.0,
            "Extraction Note": "Eligible for experimental DDoS prediction",
        })
        return r


def capture_packets(data):
    """Yield (timestamp in microseconds, link type, captured bytes, wire length).
    Supports pcap classic and pcapng Enhanced Packet Blocks, including multiple
    sections/interfaces. Untimestamped Simple Packet Blocks are rejected.
    """
    magic = data[:4]
    if magic != b"\x0a\x0d\x0d\x0a":
        endian = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        nanos = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        if len(data) < 24:
            raise ValueError("Incomplete PCAP header.")
        major, minor, _, _, snap, link = struct.unpack_from(endian+"HHIIII", data, 4)
        if major != 2 or minor != 4:
            raise ValueError("Unsupported PCAP version.")
        link &= 0xffff
        pos = 24
        while pos < len(data):
            if pos+16 > len(data):
                raise ValueError("Incomplete PCAP packet header.")
            sec, frac, n, wire = struct.unpack_from(endian+"IIII",data,pos)
            pos += 16
            if pos+n > len(data) or n > wire or (snap and n > snap) or frac >= (1_000_000_000 if nanos else 1_000_000):
                raise ValueError("Invalid or incomplete PCAP packet record.")
            yield sec*1_000_000 + (frac//1000 if nanos else frac),link,data[pos:pos+n],wire
            pos += n
        return
    pos = 0
    endian = None
    interfaces = []
    while pos < len(data):
        if pos+12 > len(data):
            raise ValueError("Incomplete PCAPNG block.")
        if data[pos:pos+4] == b"\x0a\x0d\x0d\x0a":
            bom = data[pos+8:pos+12]
            if bom not in (b"\x4d\x3c\x2b\x1a",b"\x1a\x2b\x3c\x4d"):
                raise ValueError("Invalid PCAPNG byte order.")
            endian = "<" if bom == b"\x4d\x3c\x2b\x1a" else ">"
            interfaces = []
        if endian is None:
            raise ValueError("Missing PCAPNG section header.")
        typ, size = struct.unpack_from(endian+"II",data,pos)
        if size < 12 or size%4 or pos+size > len(data) or struct.unpack_from(endian+"I",data,pos+size-4)[0] != size:
            raise ValueError("Invalid or incomplete PCAPNG block.")
        body = data[pos+8:pos+size-4]
        pos += size
        if typ == 0x0a0d0d0a:
            if len(body)<16 or struct.unpack_from(endian+"H",body,4)[0]!=1:
                raise ValueError("Unsupported PCAPNG section version.")
        elif typ == 1:
            if len(body)<8:
                raise ValueError("Invalid PCAPNG interface block.")
            link, _, snap = struct.unpack_from(endian+"HHI",body)
            resolution, offset = 1_000_000, 0
            i=8
            while i+4<=len(body):
                code, length=struct.unpack_from(endian+"HH",body,i);i+=4
                if code==0: break
                if i+length>len(body): raise ValueError("Invalid PCAPNG interface option.")
                value=body[i:i+length]
                if code==9 and length==1:
                    exp=value[0];resolution=2**(exp&127) if exp&128 else 10**exp
                if code==14 and length==8:
                    offset=struct.unpack(endian+"q",value)[0]
                i+=(length+3)//4*4
            interfaces.append((link,snap,resolution,offset))
        elif typ in (6,2):
            if len(body)<20:
                raise ValueError("Invalid PCAPNG packet block.")
            if typ==6:
                iface, hi, lo, n, wire = struct.unpack_from(endian+"IIIII",body)
            else:
                iface, _, hi, lo, n, wire = struct.unpack_from(endian+"HHIIII",body)
            if iface>=len(interfaces):
                raise ValueError("PCAPNG packet references an unknown interface.")
            link,snap,res,offset=interfaces[iface]
            if n>wire or (snap and n>snap) or 20+((n+3)//4*4)>len(body):
                raise ValueError("Invalid PCAPNG packet length.")
            ts=(((hi<<32)|lo)*1_000_000)//res + offset*1_000_000
            yield ts,link,body[20:20+n],wire
        elif typ==3:
            raise ValueError("This PCAPNG contains packets without timestamps. Export with Enhanced Packet Blocks.")
        # Other metadata blocks are not traffic records.


def ip_offset(frame, link):
    """Return L3 offset and Ethernet protocol for common wired capture formats."""
    if link == 1:  # Ethernet, including stacked VLAN headers
        if len(frame)<14: return None
        typ=int.from_bytes(frame[12:14],"big"); off=14
        while typ in (0x8100,0x88a8,0x9100):
            if len(frame)<off+4: return None
            typ=int.from_bytes(frame[off+2:off+4],"big");off+=4
        return off,typ
    if link in (101,12,228,229):  # Raw IPv4/IPv6
        if not frame: return None
        version=frame[0]>>4
        return 0,0x0800 if version==4 else 0x86dd if version==6 else 0
    if link==113:  # Linux cooked v1
        return (16,int.from_bytes(frame[14:16],"big")) if len(frame)>=16 else None
    if link==276:  # Linux cooked v2
        return (20,int.from_bytes(frame[:2],"big")) if len(frame)>=20 else None
    if link in (0,108):  # BSD loopback
        if len(frame)<5: return None
        return 4,0x0800 if frame[4]>>4==4 else 0x86dd if frame[4]>>4==6 else 0
    raise ValueError(f"Unsupported capture link-layer type {link}. Use Ethernet, raw IP, loopback or Linux cooked capture.")


def packet_info(frame, link, wire):
    loc=ip_offset(frame,link)
    if loc is None: return None
    off, typ=loc
    ip=frame[off:]
    flags=0; sport=dport=size=None; eligible=False
    if typ==0x0800 and len(ip)>=20 and ip[0]>>4==4:
        h=(ip[0]&15)*4
        total=int.from_bytes(ip[2:4],"big")
        proto=ip[9]
        src=str(ipaddress.IPv4Address(ip[12:16]));dst=str(ipaddress.IPv4Address(ip[16:20]))
        note="Unsupported IP protocol (tracking only)"
        fragmented=bool(int.from_bytes(ip[6:8],"big")&0x3fff)
        if proto in (6,17):
            note="Incomplete / fragmented transport header (tracking only)"
            if not fragmented and 20<=h<=60 and total>=h and total+off<=wire:
                transport=ip[h:]
                if len(transport)>=4:
                    sport,dport=struct.unpack_from("!HH",transport)
                if proto==6 and len(transport)>=20:
                    th=(transport[12]>>4)*4;flags=transport[13]
                    if 20<=th<=total-h and len(transport)>=th:
                        size=total-h-th
                if proto==17 and len(transport)>=8:
                    ulen=int.from_bytes(transport[4:6],"big")
                    if 8<=ulen<=total-h:
                        size=ulen-8
                if size is not None:
                    eligible=True;note=""
    elif typ==0x86dd and len(ip)>=40 and ip[0]>>4==6:
        src=str(ipaddress.IPv6Address(ip[8:24]));dst=str(ipaddress.IPv6Address(ip[24:40]))
        proto=ip[6]; h=40
        note="IPv6 (tracking only)"
        # Walk common IPv6 extension headers for endpoint tracking only.
        for _ in range(12):
            if proto in (0,43,60) and len(ip)>=h+2:
                proto, step=ip[h],(ip[h+1]+1)*8;h+=step
            elif proto==51 and len(ip)>=h+2:
                proto,step=ip[h],(ip[h+1]+2)*4;h+=step
            elif proto==44 and len(ip)>=h+8:
                nxt=ip[h];frag=int.from_bytes(ip[h+2:h+4],"big");h+=8;proto=nxt
                if frag&0xfff8: h=len(ip);break
            else: break
        if proto in (6,17) and len(ip)>=h+4:
            sport,dport=struct.unpack_from("!HH",ip,h)
        if proto==6 and len(ip)>=h+14: flags=ip[h+13]
    else:
        return None
    return src,sport,dst,dport,proto,size,eligible,note,flags


def extract_pcap(data: bytes, model_key="ospf"):
    """Return model-specific flow DataFrame and capture summary, with tracking."""
    if model_key not in ("ospf", "ddos"):
        raise ValueError("Unknown model feature pipeline.")
    flow_type = CicidsFlow if model_key == "ddos" else Flow
    if len(data) > MAX_CAPTURE_BYTES:
        raise ValueError("Capture exceeds the 200 MB processing limit. Split it into smaller files.")
    if data[:4] not in MAGICS:
        raise ValueError("Not a supported PCAP or PCAPNG file.")
    active = {}
    completed = []
    counts = Counter()
    truncated = 0
    out_of_order = 0
    last_ts = None
    capture_start = capture_end = None

    def finish(key):
        completed.append(active.pop(key))
        if len(completed) + len(active) > MAX_FLOWS:
            raise ValueError(f"Capture exceeds the {MAX_FLOWS:,}-flow processing limit. Split it into smaller files.")

    for ts, link, frame, wire in capture_packets(data):
        counts["packets_total"] += 1
        if counts["packets_total"] > MAX_PACKETS:
            raise ValueError(f"Capture exceeds the {MAX_PACKETS:,}-packet processing limit. Split it into smaller files.")
        try:
            stamp(ts)  # Validate range.
        except (ValueError, OverflowError, OSError, ArithmeticError):
            counts["packets_skipped"] += 1
            continue
        capture_start = ts if capture_start is None else min(ts, capture_start)
        capture_end = ts if capture_end is None else max(ts, capture_end)
        if last_ts is not None and ts < last_ts:
            out_of_order += 1
        last_ts = ts
        truncated += int(wire > len(frame))
        info = packet_info(frame, link, wire)
        if info is None:
            counts["packets_skipped"] += 1
            continue
        src, sp, dst, dp, proto, size, eligible, note, flags = info
        counts["packets_tracked"] += 1
        # Separate ineligible packets to avoid contaminating model features.
        ends = tuple(sorted(((src, -1 if sp is None else sp),
                             (dst, -1 if dp is None else dp))))
        key = (proto, ends, eligible, note)
        old = active.get(key)
        if old is not None and ts - old.first >= FLOW_TIMEOUT_US:
            finish(key)
            old = None
        if old is None:
            if len(completed) + len(active) >= MAX_FLOWS:
                raise ValueError(f"Capture exceeds the {MAX_FLOWS:,}-flow processing limit. Split it into smaller files.")
            old = active[key] = flow_type(src, sp, dst, dp, proto, ts, ts, eligible, note)
        if old.add(ts, size, wire, src, sp, flags):
            finish(key)
    completed.extend(active.values())
    if not completed:
        raise ValueError("No trackable IP packets were found in this capture.")
    df = pd.DataFrame([f.row() for f in sorted(completed, key=lambda f: f.first)])
    if model_key == "ospf":
        durations = df["Flow Duration"].copy()
        df[FEATURES] = prepare_model_features(df)
        df["Flow Duration"] = durations
        eligible_count = int(df[FEATURES].notna().all(axis=1).sum())
    else:
        eligible_count = int(df[CICIDS_FEATURES].notna().all(axis=1).sum())
    summary = {
        "feature_pipeline": model_key,
        "packets_total": counts["packets_total"], "packets_tracked": counts["packets_tracked"],
        "packets_skipped": counts["packets_skipped"], "truncated_packets": truncated,
        "out_of_order_packets": out_of_order, "flows_extracted": len(df),
        "eligible_flows": eligible_count, "capture_start": stamp(capture_start),
        "capture_end": stamp(capture_end),
    }
    return df, summary
