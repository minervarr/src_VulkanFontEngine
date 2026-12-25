#include "shaper.hh"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <string>

namespace vfe::shape {
namespace {

using sfnt::ByteView;
using sfnt::tag;

// Hard limits: a hostile font fails closed instead of running away.
constexpr int kMaxDepth = 6;             // nested lookup records
constexpr size_t kMaxGlyphs = 1u << 16;  // run length after substitution
constexpr size_t kMaxOpsAbs = 1500000;    // absolute cap on lookup applications per run
constexpr size_t kOpsPerSlot = 4;        // allowed applications per (lookup x glyph) slot

// Reads that return 0 when out of range. A zero count or offset leads every
// caller to "no match", so a truncated table can only ever mean less work.
uint16_t U16(const ByteView& v, size_t o) { uint16_t x = 0; v.u16(o, x); return x; }
int16_t I16(const ByteView& v, size_t o) { int16_t x = 0; v.i16(o, x); return x; }
uint32_t U32(const ByteView& v, size_t o) { uint32_t x = 0; v.u32(o, x); return x; }

// ── Coverage and ClassDef ───────────────────────────────────────────────────

int covIndex(const ByteView& t, size_t off, uint32_t gid) {
  if (off == 0 || gid > 0xFFFF) return -1;
  const uint16_t fmt = U16(t, off), n = U16(t, off + 2);
  if (fmt == 1) {
    int lo = 0, hi = int(n) - 1;
    while (lo <= hi) {
      const int mid = (lo + hi) / 2;
      const uint16_t g = U16(t, off + 4 + 2 * size_t(mid));
      if (g == gid) return mid;
      if (g < gid) lo = mid + 1; else hi = mid - 1;
    }
  } else if (fmt == 2) {
    int lo = 0, hi = int(n) - 1;
    while (lo <= hi) {
      const int mid = (lo + hi) / 2;
      const size_t r = off + 4 + 6 * size_t(mid);
      const uint16_t s = U16(t, r), e = U16(t, r + 2);
      if (gid < s) hi = mid - 1;
      else if (gid > e) lo = mid + 1;
      else return int(U16(t, r + 4)) + int(gid - s);
    }
  }
  return -1;
}

uint32_t classOf(const ByteView& t, size_t off, uint32_t gid) {
  if (off == 0 || gid > 0xFFFF) return 0;
  const uint16_t fmt = U16(t, off);
  if (fmt == 1) {
    const uint16_t start = U16(t, off + 2), n = U16(t, off + 4);
    if (gid < start || gid - start >= n) return 0;
    return U16(t, off + 6 + 2 * size_t(gid - start));
  }
  if (fmt == 2) {
    const uint16_t n = U16(t, off + 2);
    int lo = 0, hi = int(n) - 1;
    while (lo <= hi) {
      const int mid = (lo + hi) / 2;
      const size_t r = off + 4 + 6 * size_t(mid);
      const uint16_t s = U16(t, r), e = U16(t, r + 2);
      if (gid < s) hi = mid - 1;
      else if (gid > e) lo = mid + 1;
      else return U16(t, r + 4);
    }
  }
  return 0;
}

// ── ValueRecord and Anchor (GPOS) ───────────────────────────────────────────

struct Value { int32_t xp = 0, yp = 0, xa = 0, ya = 0; };

size_t valueSize(uint16_t fmt) {
  size_t n = 0;
  for (int b = 0; b < 8; ++b) n += (fmt >> b) & 1;
  return n * 2;
}

Value readValue(const ByteView& t, size_t off, uint16_t fmt) {
  Value v;
  size_t o = off;
  auto take = [&](uint16_t bit, int32_t& dst) { if (fmt & bit) { dst = I16(t, o); o += 2; } };
  take(0x1, v.xp); take(0x2, v.yp); take(0x4, v.xa); take(0x8, v.ya);
  return v;  // device-table offsets (0x10..0x80) are skipped: ppem-dependent hints
}

bool readAnchor(const ByteView& t, size_t off, int32_t& x, int32_t& y) {
  if (off == 0) return false;
  const uint16_t fmt = U16(t, off);
  if (fmt < 1 || fmt > 3) return false;
  x = I16(t, off + 2);
  y = I16(t, off + 4);
  return true;
}

// ── Per-lookup glyph digest ─────────────────────────────────────────────────
// A 1024-bit filter of every glyph a lookup can START at (the first-glyph
// coverage of all its subtables). A glyph whose bit is clear cannot match, so
// the lookup is skipped for it without touching the font tables. Bits are set
// for a superset (gid mod 1024), never a subset: results are unchanged, only
// work is saved. Anything not understood sets every bit.
struct Digest {
  uint64_t w[16] = {};
  void setAll() { for (auto& x : w) x = ~0ull; }
  void set(uint32_t gid) { w[(gid & 1023) >> 6] |= 1ull << (gid & 63); }
  bool has(uint32_t gid) const { return (w[(gid & 1023) >> 6] >> (gid & 63)) & 1; }
};

void addCoverage(const ByteView& t, size_t off, Digest& d, size_t& budget) {
  if (!off) return;
  const uint16_t fmt = U16(t, off), n = U16(t, off + 2);
  if (fmt == 1) {
    for (uint16_t k = 0; k < n; ++k) { if (!budget) { d.setAll(); return; } --budget; d.set(U16(t, off + 4 + 2 * size_t(k))); }
  } else if (fmt == 2) {
    for (uint16_t k = 0; k < n; ++k) {
      if (!budget) { d.setAll(); return; }
      --budget;
      const size_t r = off + 4 + 6 * size_t(k);
      const uint32_t s = U16(t, r), e = U16(t, r + 2);
      if (e < s) continue;
      if (e - s >= 1023) { d.setAll(); return; }
      for (uint32_t g = s; g <= e; ++g) d.set(g);
    }
  } else {
    d.setAll();
  }
}

// First-glyph coverage of one (already unwrapped) subtable.
void addSubtable(const ByteView& t, bool gpos, uint16_t ty, size_t b, Digest& d, size_t& budget) {
  const bool ctx = gpos ? (ty == 7 || ty == 8) : (ty == 5 || ty == 6);
  const bool plain = gpos ? (ty == 1 || ty == 2 || ty == 4 || ty == 6) : (ty >= 1 && ty <= 4);
  if (plain) { addCoverage(t, b + U16(t, b + 2), d, budget); return; }
  if (!ctx) { d.setAll(); return; }
  const uint16_t fmt = U16(t, b);
  if (fmt == 1 || fmt == 2) { addCoverage(t, b + U16(t, b + 2), d, budget); return; }
  if (fmt != 3) { d.setAll(); return; }
  const bool chain = gpos ? ty == 8 : ty == 6;
  if (!chain) {
    if (U16(t, b + 2) == 0) return;
    addCoverage(t, b + U16(t, b + 6), d, budget);
  } else {
    const size_t ip = b + 4 + 2 * size_t(U16(t, b + 2));
    if (U16(t, ip) == 0) return;
    addCoverage(t, b + U16(t, ip + 2), d, budget);
  }
}

std::vector<Digest> buildDigests(const ByteView& t, bool gpos) {
  std::vector<Digest> out;
  if (t.size() < 10) return out;
  const size_t ll = U16(t, 8);
  if (!ll) return out;
  const uint16_t n = U16(t, ll);
  out.resize(n);
  size_t budget = 2000000;  // hostile tables may overlap subtables: bound the work
  for (uint16_t i = 0; i < n; ++i) {
    Digest& d = out[i];
    if (!budget) { d.setAll(); continue; }
    const size_t lk = ll + U16(t, ll + 2 + 2 * size_t(i));
    const uint16_t type = U16(t, lk), ns = U16(t, lk + 4);
    for (uint16_t s = 0; s < ns; ++s) {
      if (!budget) { d.setAll(); break; }
      --budget;
      size_t b = lk + U16(t, lk + 6 + 2 * size_t(s));
      uint16_t ty = type;
      if (ty == (gpos ? 9 : 7)) {
        if (U16(t, b) != 1) continue;
        ty = U16(t, b + 2);
        b += U32(t, b + 4);
      }
      addSubtable(t, gpos, ty, b, d, budget);
    }
  }
  return out;
}

// ── The engine: one table (GSUB or GPOS) applied to one run ─────────────────

struct Run {
  std::vector<Glyph> g;
  std::vector<int> attach;  // GPOS: glyph each one is attached to, -1 none
};

class Engine {
 public:
  Engine(const ByteView& table, const ByteView& gdef, bool gpos, Run& run,
         std::set<uint16_t>& skipped, const std::vector<Digest>& digests)
      : t_(table), gdef_(gdef), gpos_(gpos), run_(run), skipped_(skipped), digests_(digests) {
    lookupList_ = U16(t_, 8);
    // Work allowed is proportional to what an honest font needs: a pass over
    // the run per lookup, with headroom for nested lookups and substitutions.
    maxGlyphs_ = std::min(kMaxGlyphs, run.g.size() * 8 + 64);
    maxOps_ = kMaxOpsAbs;
  }
  // Called once the enabled lookups are known: the allowance follows what the
  // text actually asks for, never a count the font declares.
  void setBudget(size_t enabledLookups) {
    maxOps_ = ops_ + std::min(kMaxOpsAbs, (enabledLookups + 1) * (run_.g.size() + 16) * kOpsPerSlot);
  }

  size_t lookupCount() const { return lookupList_ ? U16(t_, lookupList_) : 0; }
  bool overBudget() const { return ops_ > maxOps_ || run_.g.size() > maxGlyphs_; }
  // One unit of work. Every loop whose length a font controls ticks, so the
  // total cost is bounded by maxOps_ however the tables are built.
  bool tick() { return ++ops_ <= maxOps_; }
  void setAlternate(uint16_t lookup, uint32_t value) { alt_[lookup] = value; }

  // Apply one lookup across the whole run.
  void runLookup(uint16_t idx) {
    if (!enter(idx)) return;
    const Digest* dg = idx < digests_.size() ? &digests_[idx] : nullptr;
    for (size_t i = 0; i < run_.g.size() && !overBudget();) {
      if (dg && !dg->has(run_.g[i].gid)) { ++i; continue; }  // cannot start a match here
      if (ignored(run_.g[i].gid)) { ++i; continue; }
      size_t nx = 0; long d = 0;
      // `nx` may equal `i` after a deletion (a different glyph is now at i); the
      // op budget bounds any lookup that never advances.
      if (applyAt(idx, i, 0, nx, d)) i = nx;
      else ++i;
    }
  }

  void propagateAttachments() {
    auto& g = run_.g;
    for (size_t i = 0; i < g.size(); ++i) propagate(i);
  }

 private:
  struct Props { uint16_t flags = 0; uint16_t markSet = 0; };

  const ByteView& t_;
  const ByteView& gdef_;
  bool gpos_;
  Run& run_;
  std::set<uint16_t>& skipped_;
  const std::vector<Digest>& digests_;
  size_t lookupList_ = 0;
  size_t ops_ = 0, maxOps_ = 0, maxGlyphs_ = 0;
  Props props_;
  uint16_t curLookup_ = 0;
  std::map<uint16_t, uint32_t> alt_;

  // ── glyph filtering (lookup flags + GDEF) ──
  uint32_t glyphClass(uint32_t gid) const {
    if (gdef_.empty()) return 0;
    return classOf(gdef_, U16(gdef_, 4), gid);
  }
  bool inMarkSet(uint16_t set, uint32_t gid) const {
    if (gdef_.empty() || U16(gdef_, 2) < 2) return false;
    const size_t sets = U16(gdef_, 12);
    if (!sets) return false;
    if (set >= U16(gdef_, sets + 2)) return false;
    const uint32_t cov = U32(gdef_, sets + 4 + 4 * size_t(set));
    return covIndex(gdef_, sets + cov, gid) >= 0;
  }
  bool ignored(uint32_t gid) const { return ignoredWith(props_, gid); }
  bool ignoredWith(const Props& p, uint32_t gid) const {
    const uint32_t cls = glyphClass(gid);
    if (cls == 1 && (p.flags & 0x2)) return true;
    if (cls == 2 && (p.flags & 0x4)) return true;
    if (cls == 3) {
      if (p.flags & 0x8) return true;
      if (p.flags & 0x10) return !inMarkSet(p.markSet, gid);
      if (p.flags & 0xFF00)
        return (p.flags >> 8) != classOf(gdef_, U16(gdef_, 10), gid);
    }
    return false;
  }
  long prevOk(size_t pos, const Props& p) const {
    for (size_t j = pos; j-- > 0;)
      if (!ignoredWith(p, run_.g[j].gid)) return long(j);
    return -1;
  }
  long nextOk(size_t pos) const {
    for (size_t j = pos + 1; j < run_.g.size(); ++j)
      if (!ignored(run_.g[j].gid)) return long(j);
    return -1;
  }

  // ── lookups ──
  bool enter(uint16_t idx) {
    if (!lookupList_ || idx >= U16(t_, lookupList_)) return false;
    const size_t lk = lookupList_ + U16(t_, lookupList_ + 2 + 2 * size_t(idx));
    const uint16_t flags = U16(t_, lk + 2), n = U16(t_, lk + 4);
    props_.flags = flags;
    props_.markSet = (flags & 0x10) ? U16(t_, lk + 6 + 2 * size_t(n)) : 0;
    curLookup_ = idx;
    return true;
  }

  bool applyAt(uint16_t idx, size_t pos, int depth, size_t& next, long& delta) {
    if (depth > kMaxDepth || pos >= run_.g.size() || ++ops_ > maxOps_) return false;
    const Props savedProps = props_;
    const uint16_t savedLookup = curLookup_;
    if (!enter(idx)) { props_ = savedProps; return false; }
    const size_t lk = lookupList_ + U16(t_, lookupList_ + 2 + 2 * size_t(idx));
    const uint16_t type = U16(t_, lk), n = U16(t_, lk + 4);
    bool done = false;
    for (uint16_t s = 0; s < n && !done; ++s) {
      if (!tick()) break;
      size_t base = lk + U16(t_, lk + 6 + 2 * size_t(s));
      uint16_t ty = type;
      if (ty == (gpos_ ? 9 : 7)) {  // extension: unwrap
        if (U16(t_, base) != 1) continue;
        ty = U16(t_, base + 2);
        base += U32(t_, base + 4);
      }
      done = applySub(ty, base, pos, depth, next, delta);
    }
    props_ = savedProps;
    curLookup_ = savedLookup;
    return done;
  }

  bool applySub(uint16_t ty, size_t base, size_t pos, int depth, size_t& next, long& delta) {
    delta = 0;
    if (!gpos_) {
      switch (ty) {
        case 1: return gsubSingle(base, pos, next);
        case 2: return gsubMultiple(base, pos, next, delta);
        case 3: return gsubAlternate(base, pos, next);
        case 4: return gsubLigature(base, pos, next, delta);
        case 5: return context(false, base, pos, depth, next, delta);
        case 6: return context(true, base, pos, depth, next, delta);
        default: skipped_.insert(ty); return false;
      }
    }
    switch (ty) {
      case 1: return gposSingle(base, pos, next);
      case 2: return gposPair(base, pos, next);
      case 4: return gposMark(base, pos, next, /*markToMark=*/false);
      case 6: return gposMark(base, pos, next, /*markToMark=*/true);
      case 7: return context(false, base, pos, depth, next, delta);
      case 8: return context(true, base, pos, depth, next, delta);
      default: skipped_.insert(ty); return false;
    }
  }

  // ── GSUB ──
  bool gsubSingle(size_t b, size_t pos, size_t& next) {
    Glyph& g = run_.g[pos];
    const int idx = covIndex(t_, b + U16(t_, b + 2), g.gid);
    if (idx < 0) return false;
    const uint16_t fmt = U16(t_, b);
    if (fmt == 1) g.gid = (g.gid + uint32_t(uint16_t(I16(t_, b + 4)))) & 0xFFFF;
    else if (fmt == 2) {
      if (idx >= U16(t_, b + 4)) return false;
      g.gid = U16(t_, b + 6 + 2 * size_t(idx));
    } else return false;
    next = pos + 1;
    return true;
  }

  bool gsubMultiple(size_t b, size_t pos, size_t& next, long& delta) {
    if (U16(t_, b) != 1) return false;
    const int idx = covIndex(t_, b + U16(t_, b + 2), run_.g[pos].gid);
    if (idx < 0 || idx >= U16(t_, b + 4)) return false;
    const size_t seq = b + U16(t_, b + 6 + 2 * size_t(idx));
    const uint16_t n = U16(t_, seq);
    if (run_.g.size() + n > maxGlyphs_) return false;
    if (n == 0) {
      run_.g.erase(run_.g.begin() + long(pos));
      next = pos; delta = -1;
      return true;
    }
    Glyph first = run_.g[pos];
    std::vector<Glyph> ins(n, first);
    for (uint16_t k = 0; k < n; ++k) {
      ins[k].gid = U16(t_, seq + 2 + 2 * size_t(k));
      ins[k].xAdvance = ins[k].yAdvance = ins[k].xOffset = ins[k].yOffset = 0;
    }
    run_.g.erase(run_.g.begin() + long(pos));
    run_.g.insert(run_.g.begin() + long(pos), ins.begin(), ins.end());
    next = pos + n; delta = long(n) - 1;
    return true;
  }

  bool gsubAlternate(size_t b, size_t pos, size_t& next) {
    if (U16(t_, b) != 1) return false;
    const int idx = covIndex(t_, b + U16(t_, b + 2), run_.g[pos].gid);
    if (idx < 0 || idx >= U16(t_, b + 4)) return false;
    const size_t set = b + U16(t_, b + 6 + 2 * size_t(idx));
    const uint16_t n = U16(t_, set);
    const auto it = alt_.find(curLookup_);
    const uint32_t v = it == alt_.end() ? 1 : it->second;
    if (v == 0 || v > n) return false;
    run_.g[pos].gid = U16(t_, set + 2 + 2 * size_t(v - 1));
    next = pos + 1;
    return true;
  }

  bool gsubLigature(size_t b, size_t pos, size_t& next, long& delta) {
    if (U16(t_, b) != 1) return false;
    const int idx = covIndex(t_, b + U16(t_, b + 2), run_.g[pos].gid);
    if (idx < 0 || idx >= U16(t_, b + 4)) return false;
    const size_t set = b + U16(t_, b + 6 + 2 * size_t(idx));
    const uint16_t nLig = U16(t_, set);
    for (uint16_t li = 0; li < nLig; ++li) {
      if (!tick()) return false;
      const size_t lig = set + U16(t_, set + 2 + 2 * size_t(li));
      const uint16_t ligGlyph = U16(t_, lig), comps = U16(t_, lig + 2);
      if (comps == 0) continue;
      std::vector<size_t> at{pos};
      bool ok = true;
      size_t cur = pos;
      for (uint16_t k = 1; k < comps && ok; ++k) {
        if (!tick()) return false;
        const long j = nextOk(cur);
        if (j < 0 || run_.g[size_t(j)].gid != U16(t_, lig + 4 + 2 * size_t(k - 1))) ok = false;
        else { at.push_back(size_t(j)); cur = size_t(j); }
      }
      if (!ok) continue;
      run_.g[pos].gid = ligGlyph;
      for (size_t k = at.size(); k-- > 1;) run_.g.erase(run_.g.begin() + long(at[k]));
      next = pos + 1; delta = -long(at.size() - 1);
      return true;
    }
    return false;
  }

  // ── Context (GSUB 5/6, GPOS 7/8): same layout, different nested tables ──
  struct Rule {
    size_t base = 0;
    int btKind = 0, inKind = 0, laKind = 0;  // 0 glyph, 1 class, 2 coverage
    size_t btCls = 0, inCls = 0, laCls = 0;
    size_t btOff = 0, inOff = 0, laOff = 0, recOff = 0;
    int btN = 0, inN = 0, laN = 0, recN = 0;
    bool inIncludesFirst = false;
  };

  bool matchOne(int kind, size_t cls, size_t base, uint16_t v, uint32_t gid) const {
    switch (kind) {
      case 0: return gid == v;
      case 1: return classOf(t_, cls, gid) == v;
      default: return covIndex(t_, base + v, gid) >= 0;
    }
  }

  bool tryRule(const Rule& r, size_t pos, int depth, size_t& next, long& delta) {
    if (!tick()) return false;
    std::vector<size_t> at{pos};
    if (r.inIncludesFirst && !matchOne(r.inKind, r.inCls, r.base, U16(t_, r.inOff), run_.g[pos].gid))
      return false;
    size_t cur = pos;
    for (int k = r.inIncludesFirst ? 1 : 0; k < r.inN; ++k) {
      if (!tick()) return false;
      const long j = nextOk(cur);
      if (j < 0 || !matchOne(r.inKind, r.inCls, r.base, U16(t_, r.inOff + 2 * size_t(k)), run_.g[size_t(j)].gid))
        return false;
      at.push_back(size_t(j)); cur = size_t(j);
    }
    cur = pos;
    for (int k = 0; k < r.btN; ++k) {
      if (!tick()) return false;
      const long j = prevOk(cur, props_);
      if (j < 0 || !matchOne(r.btKind, r.btCls, r.base, U16(t_, r.btOff + 2 * size_t(k)), run_.g[size_t(j)].gid))
        return false;
      cur = size_t(j);
    }
    cur = at.back();
    for (int k = 0; k < r.laN; ++k) {
      if (!tick()) return false;
      const long j = nextOk(cur);
      if (j < 0 || !matchOne(r.laKind, r.laCls, r.base, U16(t_, r.laOff + 2 * size_t(k)), run_.g[size_t(j)].gid))
        return false;
      cur = size_t(j);
    }
    // Matched: run the nested lookups at their input positions. A nested
    // lookup that changes the run length shifts the positions after it.
    long total = 0;
    for (int k = 0; k < r.recN; ++k) {
      if (!tick()) break;
      const uint16_t seq = U16(t_, r.recOff + 4 * size_t(k));
      const uint16_t lk = U16(t_, r.recOff + 4 * size_t(k) + 2);
      if (seq >= at.size() || at[seq] >= run_.g.size()) continue;
      size_t nx = 0; long d = 0;
      if (applyAt(lk, at[seq], depth + 1, nx, d) && d != 0) {
        total += d;
        for (size_t s = size_t(seq) + 1; s < at.size(); ++s)
          at[s] = size_t(std::max<long>(long(at[s]) + d, long(at[seq])));
      }
    }
    const size_t end = size_t(std::max<long>(long(at.back()) + 1, 0));
    next = std::min(std::max(end, std::min(pos + 1, run_.g.size())), run_.g.size());
    delta = total;
    return true;
  }

  bool context(bool chain, size_t b, size_t pos, int depth, size_t& next, long& delta) {
    const uint16_t fmt = U16(t_, b);
    const uint32_t gid = run_.g[pos].gid;
    Rule r;
    r.base = b;
    if (fmt == 3) {
      if (!chain) {
        r.inN = U16(t_, b + 2); r.recN = U16(t_, b + 4);
        r.inKind = 2; r.inOff = b + 6; r.inIncludesFirst = true;
        r.recOff = b + 6 + 2 * size_t(r.inN);
      } else {
        r.btN = U16(t_, b + 2); r.btOff = b + 4; r.btKind = 2;
        const size_t ip = b + 4 + 2 * size_t(r.btN);
        r.inN = U16(t_, ip); r.inOff = ip + 2; r.inKind = 2; r.inIncludesFirst = true;
        const size_t lp = ip + 2 + 2 * size_t(r.inN);
        r.laN = U16(t_, lp); r.laOff = lp + 2; r.laKind = 2;
        const size_t rp = lp + 2 + 2 * size_t(r.laN);
        r.recN = U16(t_, rp); r.recOff = rp + 2;
      }
      if (r.inN == 0) return false;
      return tryRule(r, pos, depth, next, delta);
    }
    if (fmt != 1 && fmt != 2) return false;
    if (covIndex(t_, b + U16(t_, b + 2), gid) < 0) return false;
    size_t setOffsArr, setCount;
    size_t classBase = 0;
    int kind = 0;
    uint32_t setIdx = 0;
    if (fmt == 1) {
      setCount = U16(t_, b + 4); setOffsArr = b + 6;
      setIdx = uint32_t(covIndex(t_, b + U16(t_, b + 2), gid));
    } else if (!chain) {
      const size_t cd = b + U16(t_, b + 4);
      classBase = cd; kind = 1;
      setCount = U16(t_, b + 6); setOffsArr = b + 8;
      setIdx = classOf(t_, cd, gid);
      r.inCls = cd;
    } else {
      const uint16_t bo = U16(t_, b + 4), io = U16(t_, b + 6), lo = U16(t_, b + 8);
      r.btCls = bo ? b + bo : 0; r.inCls = io ? b + io : 0; r.laCls = lo ? b + lo : 0;
      classBase = r.inCls; kind = 1;
      setCount = U16(t_, b + 10); setOffsArr = b + 12;
      setIdx = classOf(t_, r.inCls, gid);
    }
    (void)classBase;
    if (setIdx >= setCount) return false;
    const uint16_t so = U16(t_, setOffsArr + 2 * size_t(setIdx));
    if (so == 0) return false;
    const size_t set = b + so;
    const uint16_t nRules = U16(t_, set);
    for (uint16_t k = 0; k < nRules; ++k) {
      if (!tick()) return false;
      const size_t rp = set + U16(t_, set + 2 + 2 * size_t(k));
      Rule q = r;
      q.inKind = q.btKind = q.laKind = kind;
      q.inIncludesFirst = false;
      if (!chain) {
        const uint16_t gc = U16(t_, rp);
        if (gc == 0) continue;
        q.recN = U16(t_, rp + 2);
        q.inN = gc - 1; q.inOff = rp + 4;
        q.recOff = rp + 4 + 2 * size_t(q.inN);
      } else {
        q.btN = U16(t_, rp); q.btOff = rp + 2;
        const size_t ip = rp + 2 + 2 * size_t(q.btN);
        const uint16_t ic = U16(t_, ip);
        if (ic == 0) continue;
        q.inN = ic - 1; q.inOff = ip + 2;
        const size_t lp = ip + 2 + 2 * size_t(q.inN);
        q.laN = U16(t_, lp); q.laOff = lp + 2;
        const size_t recp = lp + 2 + 2 * size_t(q.laN);
        q.recN = U16(t_, recp); q.recOff = recp + 2;
      }
      if (tryRule(q, pos, depth, next, delta)) return true;
    }
    return false;
  }

  // ── GPOS ──
  void applyValue(Glyph& g, const Value& v) {
    g.xOffset += v.xp;
    g.yOffset += v.yp;
    g.xAdvance += v.xa;  // y advance only matters for vertical text
  }

  bool gposSingle(size_t b, size_t pos, size_t& next) {
    Glyph& g = run_.g[pos];
    const int idx = covIndex(t_, b + U16(t_, b + 2), g.gid);
    if (idx < 0) return false;
    const uint16_t fmt = U16(t_, b), vf = U16(t_, b + 4);
    if (fmt == 1) applyValue(g, readValue(t_, b + 6, vf));
    else if (fmt == 2) {
      if (idx >= U16(t_, b + 6)) return false;
      applyValue(g, readValue(t_, b + 8 + valueSize(vf) * size_t(idx), vf));
    } else return false;
    next = pos + 1;
    return true;
  }

  bool gposPair(size_t b, size_t pos, size_t& next) {
    const uint16_t fmt = U16(t_, b);
    const int idx = covIndex(t_, b + U16(t_, b + 2), run_.g[pos].gid);
    if (idx < 0) return false;
    const uint16_t vf1 = U16(t_, b + 4), vf2 = U16(t_, b + 6);
    const long j = nextOk(pos);
    if (j < 0) return false;
    const uint32_t second = run_.g[size_t(j)].gid;
    const size_t s1 = valueSize(vf1), s2 = valueSize(vf2);
    size_t rec = 0;
    if (fmt == 1) {
      if (idx >= U16(t_, b + 8)) return false;
      const size_t set = b + U16(t_, b + 10 + 2 * size_t(idx));
      const uint16_t n = U16(t_, set);
      const size_t stride = 2 + s1 + s2;
      int lo = 0, hi = int(n) - 1;
      bool found = false;
      while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        const uint16_t sg = U16(t_, set + 2 + stride * size_t(mid));
        if (sg == second) { rec = set + 2 + stride * size_t(mid) + 2; found = true; break; }
        if (sg < second) lo = mid + 1; else hi = mid - 1;
      }
      if (!found) return false;
    } else if (fmt == 2) {
      const size_t cd1 = b + U16(t_, b + 8), cd2 = b + U16(t_, b + 10);
      const uint16_t n1 = U16(t_, b + 12), n2 = U16(t_, b + 14);
      const uint32_t c1 = classOf(t_, cd1, run_.g[pos].gid), c2 = classOf(t_, cd2, second);
      if (c1 >= n1 || c2 >= n2) return false;
      rec = b + 16 + (size_t(c1) * n2 + c2) * (s1 + s2);
    } else return false;
    applyValue(run_.g[pos], readValue(t_, rec, vf1));
    applyValue(run_.g[size_t(j)], readValue(t_, rec + s1, vf2));
    next = vf2 ? size_t(j) + 1 : size_t(j);
    return true;
  }

  // Mark-to-base (type 4) and mark-to-mark (type 6): same shape, different
  // second array.
  bool gposMark(size_t b, size_t pos, size_t& next, bool markToMark) {
    if (U16(t_, b) != 1) return false;
    const int mi = covIndex(t_, b + U16(t_, b + 2), run_.g[pos].gid);
    if (mi < 0) return false;
    // The glyph to attach to.
    Props p = props_;
    long j;
    if (markToMark) {
      p.flags &= ~0xE;  // marks are what we look for: keep only the mark filters
      j = prevOk(pos, p);
      if (j < 0 || glyphClass(run_.g[size_t(j)].gid) != 3) return false;
    } else {
      Props q; q.flags = 0x8;  // IgnoreMarks: the nearest non-mark glyph
      j = prevOk(pos, q);
      if (j < 0) return false;
    }
    const int bi = covIndex(t_, b + U16(t_, b + 4), run_.g[size_t(j)].gid);
    if (bi < 0) return false;
    const uint16_t classCount = U16(t_, b + 6);
    const size_t markArr = b + U16(t_, b + 8), baseArr = b + U16(t_, b + 10);
    if (mi >= U16(t_, markArr)) return false;
    const size_t mrec = markArr + 2 + 4 * size_t(mi);
    const uint16_t mclass = U16(t_, mrec);
    if (mclass >= classCount) return false;
    int32_t mx, my, bx, by;
    if (!readAnchor(t_, markArr + U16(t_, mrec + 2), mx, my)) return false;
    if (bi >= U16(t_, baseArr)) return false;
    const size_t brec = baseArr + 2 + 2 * size_t(classCount) * size_t(bi);
    if (!readAnchor(t_, baseArr + U16(t_, brec + 2 * size_t(mclass)), bx, by)) return false;
    Glyph& m = run_.g[pos];
    m.xOffset = bx - mx;
    m.yOffset = by - my;
    if (run_.attach.size() != run_.g.size()) run_.attach.assign(run_.g.size(), -1);
    run_.attach[pos] = int(j);
    next = pos + 1;
    return true;
  }

  void propagate(size_t i) {
    if (i >= run_.attach.size() || run_.attach[i] < 0) return;
    const size_t j = size_t(run_.attach[i]);
    run_.attach[i] = -1;
    // j < i always (a mark attaches to an earlier glyph) and glyphs are visited
    // in ascending order, so j is already final: no recursion, no deep stacks.
    auto& g = run_.g;
    g[i].xOffset += g[j].xOffset;
    g[i].yOffset += g[j].yOffset;
    for (size_t k = j; k < i; ++k) {
      g[i].xOffset -= g[k].xAdvance;
      g[i].yOffset -= g[k].yAdvance;
    }
  }
};

// ── Script / feature selection ──────────────────────────────────────────────

struct LookupUse { uint16_t index; uint32_t value; };

// Lookup indices (sorted, unique) of the enabled features of one table, for one
// stage. `stageTags` non-empty selects exactly those tags; `exclude` removes them.
std::vector<LookupUse> collect(const ByteView& t, uint32_t script, uint32_t language,
                               const std::map<uint32_t, uint32_t>& enabled,
                               const std::set<uint32_t>& only, const std::set<uint32_t>& exclude) {
  std::map<uint16_t, uint32_t> out;
  if (t.size() < 10) return {};
  const size_t scriptList = U16(t, 4), featureList = U16(t, 6);
  if (!scriptList || !featureList) return {};
  const uint32_t tryScripts[] = {script, tag('D', 'F', 'L', 'T'), tag('d', 'f', 'l', 't'), tag('l', 'a', 't', 'n')};
  size_t scriptTbl = 0;
  for (uint32_t s : tryScripts) {
    const uint16_t n = U16(t, scriptList);
    for (uint16_t k = 0; k < n && !scriptTbl; ++k)
      if (U32(t, scriptList + 2 + 6 * size_t(k)) == s)
        scriptTbl = scriptList + U16(t, scriptList + 2 + 6 * size_t(k) + 4);
    if (scriptTbl) break;
  }
  if (!scriptTbl) return {};
  size_t lang = 0;
  if (language) {
    const uint16_t n = U16(t, scriptTbl + 2);
    for (uint16_t k = 0; k < n; ++k)
      if (U32(t, scriptTbl + 4 + 6 * size_t(k)) == language) lang = scriptTbl + U16(t, scriptTbl + 4 + 6 * size_t(k) + 4);
  }
  if (!lang && U16(t, scriptTbl)) lang = scriptTbl + U16(t, scriptTbl);
  if (!lang) return {};
  std::vector<uint16_t> featIdx;
  const uint16_t req = U16(t, lang + 2), nf = U16(t, lang + 4);
  if (req != 0xFFFF) featIdx.push_back(req);
  for (uint16_t k = 0; k < nf; ++k) featIdx.push_back(U16(t, lang + 6 + 2 * size_t(k)));
  const size_t lookupListOff = U16(t, 8);
  const uint16_t nLookups = lookupListOff ? U16(t, lookupListOff) : 0;
  size_t budget = 1u << 20;  // hostile tables can overlap: bound total iterations
  for (uint16_t fi : featIdx) {
    if (budget == 0) break;
    if (fi >= U16(t, featureList)) continue;
    const size_t rec = featureList + 2 + 6 * size_t(fi);
    const uint32_t ftag = U32(t, rec);
    const bool isReq = fi == req;
    const auto en = enabled.find(ftag);
    if (!isReq && en == enabled.end()) continue;
    if (!only.empty() && !only.count(ftag)) continue;
    if (exclude.count(ftag)) continue;
    const size_t feat = featureList + U16(t, rec + 4);
    const uint16_t nl = U16(t, feat + 2);
    for (uint16_t k = 0; k < nl; ++k) {
      if (budget == 0) break;
      --budget;
      const uint16_t li = U16(t, feat + 4 + 2 * size_t(k));
      if (li >= nLookups) continue;
      if (!out.count(li)) out[li] = en == enabled.end() ? 1 : en->second;
    }
  }
  std::vector<LookupUse> v;
  for (auto& kv : out) v.push_back({kv.first, kv.second});
  return v;
}

}  // namespace

struct Shaper::PlanCache {
  std::vector<Digest> gsubDigests, gposDigests;  // built once in init, read-only after
  std::mutex m;
  std::map<std::string, std::vector<std::pair<uint16_t, uint32_t>>> plans;
  static constexpr size_t kMaxPlans = 128;
};

std::vector<Feature> defaultFeatures() {
  std::vector<Feature> f;
  for (const char* s : {"rvrn", "ccmp", "locl", "rlig", "liga", "clig", "calt", "rclt", "kern", "mark",
                        "mkmk", "dist", "abvm", "blwm", "curs"})
    f.push_back({tag(s[0], s[1], s[2], s[3]), 1});
  return f;
}

bool Shaper::init(const sfnt::Font& font) {
  font_ = &font;
  gsub_ = font.table(tag('G', 'S', 'U', 'B'));
  gpos_ = font.table(tag('G', 'P', 'O', 'S'));
  gdef_ = font.table(tag('G', 'D', 'E', 'F'));
  plans_ = std::make_shared<PlanCache>();
  plans_->gsubDigests = buildDigests(gsub_, false);
  plans_->gposDigests = buildDigests(gpos_, true);
  return true;
}

bool Shaper::shape(const uint32_t* cps, size_t n, const Options& opt, Result& out) const {
  out = Result();
  if (!font_ || (n && !cps) || n > kMaxGlyphs) return false;
  Run run;
  run.g.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    Glyph g;
    g.gid = font_->glyphForCodepoint(cps[i]);
    g.cluster = uint32_t(i);
    sfnt::HMetric m;
    font_->hmtx(g.gid, m);
    g.xAdvance = m.advance;
    run.g.push_back(g);
  }

  std::map<uint32_t, uint32_t> enabled;
  for (const Feature& f : opt.features)
    if (f.value) enabled[f.tag] = f.value;

  // Lookup selection is a pure function of (table, script, language, features,
  // stage): memoized, since a text engine shapes thousands of runs with a few
  // distinct feature sets.
  std::string keyBase = std::to_string(opt.script) + "/" + std::to_string(opt.language);
  for (const auto& kv : enabled) keyBase += "/" + std::to_string(kv.first) + "=" + std::to_string(kv.second);
  auto select = [&](char table, const ByteView& t, int stage, const std::set<uint32_t>& only,
                    const std::set<uint32_t>& exclude) {
    const std::string key = std::string(1, table) + char('0' + stage) + keyBase;
    if (plans_) {
      std::lock_guard<std::mutex> lock(plans_->m);
      const auto it = plans_->plans.find(key);
      if (it != plans_->plans.end()) {
        std::vector<LookupUse> v;
        for (const auto& p : it->second) v.push_back({p.first, p.second});
        return v;
      }
    }
    auto v = collect(t, opt.script, opt.language, enabled, only, exclude);
    if (plans_) {
      std::lock_guard<std::mutex> lock(plans_->m);
      if (plans_->plans.size() >= PlanCache::kMaxPlans) plans_->plans.clear();
      auto& slot = plans_->plans[key];
      for (const auto& u : v) slot.push_back({u.index, u.value});
    }
    return v;
  };

  std::set<uint16_t> skippedGsub, skippedGpos;
  const std::set<uint32_t> rvrn{tag('r', 'v', 'r', 'n')};
  bool exceeded = false;

  if (!gsub_.empty()) {
    Engine e(gsub_, gdef_, false, run, skippedGsub, plans_->gsubDigests);
    // HarfBuzz runs rvrn alone first, then every other feature's lookups merged
    // in lookup-index order; the same two stages here.
    for (int stage = 0; stage < 2; ++stage) {
      const auto uses = select('S', gsub_, stage, stage == 0 ? rvrn : std::set<uint32_t>{},
                               stage == 0 ? std::set<uint32_t>{} : rvrn);
      e.setBudget(uses.size());
      for (const LookupUse& u : uses) e.setAlternate(u.index, u.value);
      for (const LookupUse& u : uses) { e.runLookup(u.index); if (e.overBudget()) { exceeded = true; break; } }
      if (exceeded) break;
    }
  }
  if (exceeded) return false;

  // Advances come from the glyphs that survived substitution, not from the
  // code points they replaced (a ligature has its own width).
  for (Glyph& g : run.g) {
    sfnt::HMetric m;
    font_->hmtx(g.gid, m);
    g.xAdvance = m.advance;
    g.yAdvance = 0;
    g.xOffset = g.yOffset = 0;
  }

  if (!gpos_.empty()) {
    run.attach.assign(run.g.size(), -1);
    Engine e(gpos_, gdef_, true, run, skippedGpos, plans_->gposDigests);
    const auto uses = select('P', gpos_, 0, {}, {});
    e.setBudget(uses.size());
    for (const LookupUse& u : uses) { e.runLookup(u.index); if (e.overBudget()) return false; }
    e.propagateAttachments();
  }

  // Mark glyphs (GDEF class 3) take no horizontal space. Done after GPOS, as
  // HarfBuzz does, so a pair adjustment on a mark is discarded with the width.
  if (!gdef_.empty()) {
    const size_t classDef = U16(gdef_, 4);
    for (Glyph& g : run.g)
      if (classOf(gdef_, classDef, g.gid) == 3) g.xAdvance = 0;
  }

  out.glyphs = std::move(run.g);
  for (uint16_t t : skippedGsub) out.skippedLookupTypes.push_back({tag('G', 'S', 'U', 'B'), t});
  for (uint16_t t : skippedGpos) out.skippedLookupTypes.push_back({tag('G', 'P', 'O', 'S'), t});
  return true;
}

}  // namespace vfe::shape
