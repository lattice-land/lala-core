// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_FORMULA_ARENA_HPP
#define LALA_CORE_FORMULA_ARENA_HPP

#include <cstdint>
#include <cstring>
#include <optional>
#include <initializer_list>
#include <string>
#include "battery/vector.hpp"
#include "battery/span.hpp"
#include "battery/tuple.hpp"
#include "sort.hpp"
#include "symbol.hpp"
#include "ast.hpp"

/** A compact representation of formulas.
 *
 * All the nodes of a formula are stored in a single buffer, the `FormulaArena`, and a node refers to its children by `Ref`, a 32-bit handle.
 * Variables, Booleans and small integers are stored inside the `Ref` itself, so they take no node.
 * Compared to `TFormula` (80 bytes per node, including each occurrence of a variable or constant), this takes 7-10x less memory on the MiniZinc Challenge instances.
 *
 * A `Ref` is the index of a node in its arena: holding the same `Ref` in several places is free, and the node is shared.
 * Consequently, an in-place edit (`children_mut`, `set_op`) is visible through every `Ref` to that node: only edit nodes you created and did not share. */

namespace lala {

/** \return `true` if `op` is a built-in function or predicate symbol (`Sig`), `false` for an extended symbol. */
CUDA constexpr inline bool is_builtin(SymID op) {
  return op.id() >= 0 && op.id() < NUM_BUILTIN_SYMBOLS;
}

/** The symbol of a built-in function or predicate: its identifier is its `Sig` value (see `NUM_BUILTIN_SYMBOLS`). */
CUDA constexpr inline SymID sym_of(Sig sig) {
  return SymID::from_id(static_cast<int>(sig));
}

/** \pre `is_builtin(op)`. */
CUDA constexpr inline Sig sig_of(SymID op) {
  assert(is_builtin(op));
  return static_cast<Sig>(op.id());
}

/** A reference to a term, 32 bits: a 2-bit tag (low bits) and a 30-bit payload.
 * Variables (`VAR`, the payload is the identifier of the symbol), Booleans (`BOOL`) and integers in `[MIN_INT, MAX_INT]` (`INT`) live in the reference itself.
 * Every other term is a node in a `FormulaArena` (`NODE`), and the payload is its offset in the buffer of the arena. */
class Ref {
  uint32_t bits;
  CUDA constexpr explicit Ref(uint32_t bits): bits(bits) {}

public:
  enum Tag : uint32_t { NODE = 0, VAR = 1, INT = 2, BOOL = 3 };
  static constexpr int32_t MIN_INT = -(1 << 29);
  static constexpr int32_t MAX_INT = (1 << 29) - 1;
  static constexpr uint32_t MAX_PAYLOAD = (1u << 30) - 1;

  /** The default reference is `true`. */
  CUDA constexpr Ref(): bits((1u << 2) | BOOL) {}

  CUDA static constexpr Ref from_bits(uint32_t b) { return Ref(b); }

  CUDA static constexpr Ref node(uint32_t offset) {
    assert(offset <= MAX_PAYLOAD);
    return Ref((offset << 2) | NODE);
  }

  CUDA static constexpr Ref var(SymID x) {
    assert(x.is_valid() && static_cast<uint32_t>(x.id()) <= MAX_PAYLOAD);
    return Ref((static_cast<uint32_t>(x.id()) << 2) | VAR);
  }

  CUDA static constexpr Ref boolean(bool b) {
    return Ref((static_cast<uint32_t>(b) << 2) | BOOL);
  }

  CUDA static constexpr bool fits_inline(logic_int v) {
    return v >= MIN_INT && v <= MAX_INT;
  }

  /** \pre `fits_inline(v)`; use `FormulaArena::make_int` for any integer. */
  CUDA static constexpr Ref small_int(logic_int v) {
    assert(fits_inline(v));
    return Ref((static_cast<uint32_t>(static_cast<int32_t>(v)) << 2) | INT);
  }

  CUDA constexpr Tag tag() const { return static_cast<Tag>(bits & 3u); }
  CUDA constexpr bool is_node() const { return tag() == NODE; }
  CUDA constexpr bool is_var() const { return tag() == VAR; }
  CUDA constexpr bool is_small_int() const { return tag() == INT; }
  CUDA constexpr bool is_bool() const { return tag() == BOOL; }

  CUDA constexpr uint32_t offset() const { assert(is_node()); return bits >> 2; }
  CUDA constexpr SymID var() const { assert(is_var()); return SymID::from_id(static_cast<int>(bits >> 2)); }
  CUDA constexpr bool boolean() const { assert(is_bool()); return (bits >> 2) != 0; }
  /** Arithmetic right shift (defined since C++20) restores the sign. */
  CUDA constexpr logic_int small_int_value() const { assert(is_small_int()); return static_cast<int32_t>(bits) >> 2; }
  CUDA constexpr uint32_t raw() const { return bits; }

  CUDA constexpr bool operator==(const Ref& other) const { return bits == other.bits; }
  CUDA constexpr bool operator!=(const Ref& other) const { return bits != other.bits; }
};

static_assert(sizeof(Ref) == 4);

/** The kinds of node, stored in the 3 low bits of the first word of a node. */
enum class NodeKind : uint8_t {
  APP = 0,      ///< `op(c1, ..., cn)`, `op` is a built-in (`Sig`) or an extended symbol. Payload: `Ref[n]`.
  SET = 1,      ///< `{l1..u1, ..., ln..un}`. Payload: `Ref[2n]`, the bounds of the intervals.
  EXISTS = 2,   ///< `var x:sort`. No payload: `x` and the sort are in the header.
  BIG_INT = 3,  ///< An integer outside `[Ref::MIN_INT, Ref::MAX_INT]`. Payload: an int64 (2 words).
  REAL = 4,     ///< A real number approximated by the interval `[lb, ub]`. Payload: 2 doubles (4 words).
  FORWARDED = 7 ///< Internal to `FormulaArena::compact`.
};

/** The header of a node, decoded from its first two words: `word0 = kind | n << 3` and `word1 = sym`. */
struct NodeHeader {
  NodeKind kind;
  /** APP: the arity. SET: the number of intervals. EXISTS: the code of the sort (4 bits per nesting level, see `FormulaArena`). */
  uint32_t n;
  /** APP: the operator. EXISTS: the variable. */
  SymID sym;
};

/** The nodes of a formula, in a single buffer, and the roots of the formula: the formula is the conjunction of its roots (`true` if there is none).
 * Every 32-bit word of the buffer is a `Ref`; the header and the payload of a node are stored as raw bits (`Ref::from_bits`).
 * Hence the children of a node are a real array of `Ref`, and `children()` is a span over the buffer, on the host and on the device.
 * A `Ref` remains valid when the buffer grows, but a span returned by `children()` does not survive a `make*` that reallocates the buffer.
 * `compact()` renumbers the nodes: only the roots survive it.
 * The construction functions are host-only. */
template <class Allocator = battery::standard_allocator>
class FormulaArena {
public:
  using allocator_type = Allocator;
  using this_type = FormulaArena<Allocator>;
  using sort_type = Sort<Allocator>;

  /** The maximal arity of a node, and maximal number of intervals of a set. */
  static constexpr uint32_t MAX_N = (1u << 29) - 1;
  /** The maximal nesting of sorts (e.g., `Set of Set of Int` has depth 3). */
  static constexpr int MAX_SORT_DEPTH = 7;

private:
  battery::vector<Ref, allocator_type> words;
  battery::vector<Ref, allocator_type> roots_;

  CUDA uint32_t word(size_t i) const { return words[i].raw(); }

  /** Ensure that `extra` more elements can be pushed in `v` without reallocation; grows by 1.5x to bound the unused capacity. */
  static void ensure_capacity(battery::vector<Ref, allocator_type>& v, size_t extra) {
    size_t needed = v.size() + extra;
    if(needed > v.capacity()) {
      size_t grown = v.capacity() + v.capacity() / 2;
      v.reserve(grown > needed ? grown : needed);
    }
  }

  void push_word(uint32_t w) {
    words.push_back(Ref::from_bits(w));
  }

  /** Push the header of a node; the capacity must have been ensured before. */
  uint32_t push_header(NodeKind kind, uint32_t n, int sym) {
    assert(fits_n(n));
    assert(words.size() <= Ref::MAX_PAYLOAD);
    uint32_t offset = static_cast<uint32_t>(words.size());
    push_word(static_cast<uint32_t>(kind) | (n << 3));
    push_word(static_cast<uint32_t>(sym));
    return offset;
  }

  CUDA static size_t size_of(NodeKind kind, uint32_t n) {
    switch(kind) {
      case NodeKind::APP: return 2 + n;
      case NodeKind::SET: return 2 + 2 * static_cast<size_t>(n);
      case NodeKind::EXISTS: return 2;
      case NodeKind::BIG_INT: return 4;
      case NodeKind::REAL: return 6;
      default: assert(false); return 2;
    }
  }

  static uint32_t encode_sort(const sort_type& sort) {
    uint32_t code = 0;
    int depth = 0;
    for(const sort_type* s = &sort; s != nullptr; s = s->sub.get()) {
      assert(depth < MAX_SORT_DEPTH);
      code |= (static_cast<uint32_t>(s->tag) + 1) << (4 * depth);
      ++depth;
    }
    return code;
  }

  static sort_type decode_sort(uint32_t code, const allocator_type& alloc) {
    int depth = 0;
    while(depth < MAX_SORT_DEPTH && ((code >> (4 * depth)) & 15) != 0) { ++depth; }
    assert(depth > 0);
    auto tag_at = [&](int i) { return static_cast<typename sort_type::Tag>(((code >> (4 * i)) & 15) - 1); };
    sort_type s(tag_at(depth - 1));
    for(int i = depth - 2; i >= 0; --i) {
      s = sort_type(tag_at(i), std::move(s), alloc);
    }
    return s;
  }

public:
  CUDA FormulaArena(const allocator_type& alloc = allocator_type()): words(alloc), roots_(alloc) {}
  FormulaArena(const this_type&) = default;
  FormulaArena(this_type&&) = default;
  this_type& operator=(const this_type&) = default;
  this_type& operator=(this_type&&) = default;

  CUDA allocator_type get_allocator() const { return words.get_allocator(); }

  /** \return `true` if `n` children (or intervals) fit in the header of a node. */
  CUDA static constexpr bool fits_n(size_t n) { return n <= MAX_N; }

  /** \return `true` if the depth of `sort` is at most `MAX_SORT_DEPTH`. */
  static bool fits_sort(const sort_type& sort) {
    int depth = 0;
    for(const sort_type* s = &sort; s != nullptr; s = s->sub.get()) { ++depth; }
    return depth <= MAX_SORT_DEPTH;
  }

  /* --- Construction (host) --- */

  CUDA static constexpr Ref make_true() { return Ref::boolean(true); }
  CUDA static constexpr Ref make_false() { return Ref::boolean(false); }
  CUDA static constexpr Ref make_bool(bool b) { return Ref::boolean(b); }
  CUDA static constexpr Ref make_var(SymID x) { return Ref::var(x); }

  /** `op(children...)`. If `flatten` and `op` is a built-in associative symbol, the children `op(...)` are merged into the new node (as `TFormula::make_nary`). */
  Ref make(SymID op, battery::span<const Ref> children, bool flatten = true) {
    assert(op.is_valid());
    bool merge = flatten && is_builtin(op) && is_associative(sig_of(op));
    size_t n = children.size();
    if(merge) {
      n = 0;
      for(Ref c : children) {
        n += is_app_of(c, op) ? arity(c) : 1;
      }
    }
    // `children` might be a span over `words` (e.g. the children of another node): we compute its position before the buffer is reallocated.
    const Ref* base = words.data();
    bool aliased = words.size() > 0 && children.data() >= base && children.data() < base + words.size();
    size_t alias_offset = aliased ? static_cast<size_t>(children.data() - base) : 0;
    ensure_capacity(words, 2 + n);
    const Ref* src = aliased ? words.data() + alias_offset : children.data();
    Ref res = Ref::node(push_header(NodeKind::APP, static_cast<uint32_t>(n), op.id()));
    for(size_t i = 0; i < children.size(); ++i) {
      Ref c = src[i];
      if(merge && is_app_of(c, op)) {
        size_t first = c.offset() + 2;
        size_t k = arity(c);
        for(size_t j = 0; j < k; ++j) {
          words.push_back(words[first + j]);
        }
      }
      else {
        words.push_back(c);
      }
    }
    return res;
  }

  Ref make(Sig sig, battery::span<const Ref> children, bool flatten = true) {
    return make(sym_of(sig), children, flatten);
  }

  Ref make(SymID op, std::initializer_list<Ref> children, bool flatten = true) {
    return make(op, battery::span<const Ref>(children.begin(), children.size()), flatten);
  }

  Ref make(Sig sig, std::initializer_list<Ref> children, bool flatten = true) {
    return make(sym_of(sig), children, flatten);
  }

  /** A set of intervals, given by their bounds: `bounds = {l1, u1, l2, u2, ...}`. */
  Ref make_set(battery::span<const Ref> bounds) {
    assert(bounds.size() % 2 == 0);
    const Ref* base = words.data();
    bool aliased = words.size() > 0 && bounds.data() >= base && bounds.data() < base + words.size();
    size_t alias_offset = aliased ? static_cast<size_t>(bounds.data() - base) : 0;
    ensure_capacity(words, 2 + bounds.size());
    const Ref* src = aliased ? words.data() + alias_offset : bounds.data();
    Ref res = Ref::node(push_header(NodeKind::SET, static_cast<uint32_t>(bounds.size() / 2), 0));
    for(size_t i = 0; i < bounds.size(); ++i) {
      words.push_back(src[i]);
    }
    return res;
  }

  Ref make_set(std::initializer_list<Ref> bounds) {
    return make_set(battery::span<const Ref>(bounds.begin(), bounds.size()));
  }

  template <class Alloc2>
  Ref make_exists(SymID x, const Sort<Alloc2>& sort) {
    assert(x.is_valid());
    ensure_capacity(words, 2);
    return Ref::node(push_header(NodeKind::EXISTS, encode_sort(sort_type(sort, get_allocator())), x.id()));
  }

  /** Any integer: in the reference if it fits, otherwise in a node. */
  Ref make_int(logic_int v) {
    if(Ref::fits_inline(v)) {
      return Ref::small_int(v);
    }
    ensure_capacity(words, 4);
    Ref res = Ref::node(push_header(NodeKind::BIG_INT, 0, 0));
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    push_word(static_cast<uint32_t>(bits));
    push_word(static_cast<uint32_t>(bits >> 32));
    return res;
  }

  Ref make_real(double lb, double ub) {
    ensure_capacity(words, 6);
    Ref res = Ref::node(push_header(NodeKind::REAL, 0, 0));
    for(double d : {lb, ub}) {
      uint64_t bits;
      std::memcpy(&bits, &d, sizeof(bits));
      push_word(static_cast<uint32_t>(bits));
      push_word(static_cast<uint32_t>(bits >> 32));
    }
    return res;
  }

  /** A deep copy of the term `r` of `other` (possibly this arena) into this arena. Shared nodes are copied as many times as they occur. */
  template <class Alloc2>
  Ref copy_from(const FormulaArena<Alloc2>& other, Ref r) {
    if(!r.is_node()) {
      return r;
    }
    switch(other.kind(r)) {
      case NodeKind::BIG_INT: return make_int(other.int_value(r));
      case NodeKind::REAL: return make_real(battery::get<0>(other.real(r)), battery::get<1>(other.real(r)));
      case NodeKind::EXISTS: return make_exists(other.exists_var(r), other.exists_sort(r));
      case NodeKind::SET:
      case NodeKind::APP: {
        // The children are read by index: `other` might be this arena, whose buffer can be reallocated by the copies.
        size_t k = other.children(r).size();
        battery::vector<Ref, allocator_type> copied(get_allocator());
        copied.reserve(k);
        for(size_t i = 0; i < k; ++i) {
          copied.push_back(copy_from(other, other.child(r, i)));
        }
        battery::span<const Ref> cs(copied.data(), copied.size());
        return other.kind(r) == NodeKind::SET ? make_set(cs) : make(other.op(r), cs, false);
      }
      default: assert(false); return r;
    }
  }

  /* --- Roots --- */

  /** Add `r` to the conjunction of the roots. If `flatten`, a conjunction `r` is split into several roots. */
  void push_root(Ref r, bool flatten = true) {
    if(flatten && is_app_of(r, sym_of(AND))) {
      size_t first = r.offset() + 2;
      size_t k = arity(r);
      for(size_t i = 0; i < k; ++i) {
        push_root(words[first + i], true);
      }
    }
    else {
      ensure_capacity(roots_, 1);
      roots_.push_back(r);
    }
  }

  CUDA battery::span<const Ref> roots() const { return battery::span<const Ref>(roots_.data(), roots_.size()); }
  CUDA battery::span<Ref> roots_mut() { return battery::span<Ref>(roots_.data(), roots_.size()); }

  /** Replace the roots by `new_roots` (they are not flattened). */
  void set_roots(battery::span<const Ref> new_roots) {
    battery::vector<Ref, allocator_type> rs(get_allocator());
    rs.reserve(new_roots.size());
    for(Ref r : new_roots) { rs.push_back(r); }
    roots_ = std::move(rs);
  }

  void clear_roots() { roots_ = battery::vector<Ref, allocator_type>(get_allocator()); }

  /* --- Reading (host and device) --- */

  CUDA NodeHeader header(Ref r) const {
    uint32_t w0 = word(r.offset());
    return NodeHeader{static_cast<NodeKind>(w0 & 7u), w0 >> 3, SymID::from_id(static_cast<int>(word(r.offset() + 1)))};
  }

  CUDA NodeKind kind(Ref r) const { return static_cast<NodeKind>(word(r.offset()) & 7u); }
  CUDA bool is_app(Ref r) const { return r.is_node() && kind(r) == NodeKind::APP; }
  CUDA bool is_app_of(Ref r, SymID op) const { return is_app(r) && this->op(r) == op; }
  CUDA bool is_app_of(Ref r, Sig sig) const { return is_app_of(r, sym_of(sig)); }
  CUDA bool is_set(Ref r) const { return r.is_node() && kind(r) == NodeKind::SET; }
  CUDA bool is_exists(Ref r) const { return r.is_node() && kind(r) == NodeKind::EXISTS; }
  CUDA bool is_real(Ref r) const { return r.is_node() && kind(r) == NodeKind::REAL; }
  /** Integers in the reference or in a node. */
  CUDA bool is_int(Ref r) const { return r.is_small_int() || (r.is_node() && kind(r) == NodeKind::BIG_INT); }

  /** APP: the number of children. SET: the number of intervals. */
  CUDA uint32_t arity(Ref r) const { return word(r.offset()) >> 3; }

  /** APP: the operator. */
  CUDA SymID op(Ref r) const { assert(is_app(r)); return SymID::from_id(static_cast<int>(word(r.offset() + 1))); }

  /** APP: its `n` children. SET: the `2n` bounds of its intervals. */
  CUDA battery::span<const Ref> children(Ref r) const {
    NodeHeader h = header(r);
    assert(h.kind == NodeKind::APP || h.kind == NodeKind::SET);
    size_t k = h.kind == NodeKind::SET ? 2 * static_cast<size_t>(h.n) : h.n;
    return battery::span<const Ref>(words.data() + r.offset() + 2, k);
  }

  CUDA Ref child(Ref r, size_t i) const { return children(r)[i]; }

  CUDA SymID exists_var(Ref r) const { assert(is_exists(r)); return header(r).sym; }
  CUDA uint32_t exists_sort_code(Ref r) const { assert(is_exists(r)); return arity(r); }
  sort_type exists_sort(Ref r) const { return decode_sort(exists_sort_code(r), get_allocator()); }

  CUDA logic_int int_value(Ref r) const {
    assert(is_int(r));
    if(r.is_small_int()) {
      return r.small_int_value();
    }
    uint64_t bits = static_cast<uint64_t>(word(r.offset() + 2)) | (static_cast<uint64_t>(word(r.offset() + 3)) << 32);
    logic_int v;
    memcpy(&v, &bits, sizeof(v));
    return v;
  }

  CUDA logic_real real(Ref r) const {
    assert(is_real(r));
    double d[2];
    for(int i = 0; i < 2; ++i) {
      uint64_t bits = static_cast<uint64_t>(word(r.offset() + 2 + 2*i)) | (static_cast<uint64_t>(word(r.offset() + 3 + 2*i)) << 32);
      memcpy(&d[i], &bits, sizeof(double));
    }
    return battery::make_tuple(d[0], d[1]);
  }

  /** The number of bytes of the nodes (the roots are not included). */
  CUDA size_t bytes() const { return words.size() * sizeof(Ref); }
  CUDA size_t capacity_bytes() const { return words.capacity() * sizeof(Ref); }
  CUDA size_t roots_bytes() const { return roots_.size() * sizeof(Ref); }

  /* --- In-place edits (pre: the node is not shared) --- */

  /** Overwrite the children of an APP node (or the bounds of a SET node); a child can be replaced by any `Ref`. */
  CUDA battery::span<Ref> children_mut(Ref r) {
    NodeHeader h = header(r);
    assert(h.kind == NodeKind::APP || h.kind == NodeKind::SET);
    size_t k = h.kind == NodeKind::SET ? 2 * static_cast<size_t>(h.n) : h.n;
    return battery::span<Ref>(words.data() + r.offset() + 2, k);
  }

  CUDA void set_op(Ref r, SymID op) {
    assert(is_app(r) && op.is_valid());
    words[r.offset() + 1] = Ref::from_bits(static_cast<uint32_t>(op.id()));
  }

  /* --- Memory --- */

  void reserve(size_t num_words, size_t num_roots) {
    words.reserve(num_words);
    roots_.reserve(num_roots);
  }

  /** Remove the unused capacity of the buffers. */
  void shrink_to_fit() {
    words.shrink_to_fit();
    roots_.shrink_to_fit();
  }

  /** Keep only the nodes reachable from the roots, renumber them, and update the roots.
   * A node shared by several parents stays shared. Every `Ref` held outside the roots is invalidated.
   * The reachable nodes are copied into a new buffer (Cheney's algorithm), each copied node leaving a forwarding marker in the old buffer. */
  void compact() {
    battery::vector<Ref, allocator_type> to(get_allocator());
    auto forward = [&](Ref r) -> Ref {
      if(!r.is_node()) {
        return r;
      }
      size_t o = r.offset();
      uint32_t w0 = words[o].raw();
      if(static_cast<NodeKind>(w0 & 7u) == NodeKind::FORWARDED) {
        return Ref::node(words[o + 1].raw());
      }
      size_t size = size_of(static_cast<NodeKind>(w0 & 7u), w0 >> 3);
      ensure_capacity(to, size);
      uint32_t new_offset = static_cast<uint32_t>(to.size());
      for(size_t i = 0; i < size; ++i) {
        to.push_back(words[o + i]);
      }
      words[o] = Ref::from_bits(static_cast<uint32_t>(NodeKind::FORWARDED));
      words[o + 1] = Ref::from_bits(new_offset);
      return Ref::node(new_offset);
    };
    for(size_t i = 0; i < roots_.size(); ++i) {
      roots_[i] = forward(roots_[i]);
    }
    size_t scan = 0;
    while(scan < to.size()) {
      uint32_t w0 = to[scan].raw();
      NodeKind k = static_cast<NodeKind>(w0 & 7u);
      uint32_t n = w0 >> 3;
      if(k == NodeKind::APP || k == NodeKind::SET) {
        size_t num_children = k == NodeKind::SET ? 2 * static_cast<size_t>(n) : n;
        for(size_t j = 0; j < num_children; ++j) {
          Ref f = forward(to[scan + 2 + j]);
          to[scan + 2 + j] = f;
        }
      }
      scan += size_of(k, n);
    }
    words = std::move(to);
  }

  /* --- Comparison and printing --- */

  /** Structural equality of `a` in this arena and `b` in `other`. */
  template <class Alloc2>
  bool equal(Ref a, const FormulaArena<Alloc2>& other, Ref b) const {
    if(a.tag() != b.tag()) {
      return false;
    }
    if(!a.is_node()) {
      return a == b;
    }
    NodeHeader ha = header(a);
    NodeHeader hb = other.header(b);
    if(ha.kind != hb.kind || ha.n != hb.n) {
      return false;
    }
    switch(ha.kind) {
      case NodeKind::APP:
      case NodeKind::SET: {
        if(ha.kind == NodeKind::APP && ha.sym != hb.sym) {
          return false;
        }
        auto ca = children(a);
        auto cb = other.children(b);
        for(size_t i = 0; i < ca.size(); ++i) {
          if(!equal(ca[i], other, cb[i])) {
            return false;
          }
        }
        return true;
      }
      case NodeKind::EXISTS: return ha.sym == hb.sym;
      case NodeKind::BIG_INT: return int_value(a) == other.int_value(b);
      case NodeKind::REAL: return real(a) == other.real(b);
      default: assert(false); return false;
    }
  }

  bool equal(Ref a, Ref b) const { return equal(a, *this, b); }

  /** Print `r` with the same syntax as `TFormula::print`. */
  void print(Ref r, bool top_level = false) const {
    if(top_level) {
      printf("%% ");
    }
    switch(r.tag()) {
      case Ref::BOOL: printf("%s", r.boolean() ? "true" : "false"); return;
      case Ref::INT: printf("%lld", r.small_int_value()); return;
      case Ref::VAR: r.var().print(); return;
      case Ref::NODE: break;
    }
    switch(kind(r)) {
      case NodeKind::BIG_INT: printf("%lld", int_value(r)); break;
      case NodeKind::REAL: {
        auto [lb, ub] = real(r);
        if(lb == ub) { printf("%.50lf", lb); }
        else { printf("[%.50lf..%.50lf]", lb, ub); }
        break;
      }
      case NodeKind::SET: {
        auto bounds = children(r);
        printf("{");
        for(size_t i = 0; i < bounds.size(); i += 2) {
          if(equal(bounds[i], bounds[i + 1])) {
            print(bounds[i]);
          }
          else {
            printf("[");
            print(bounds[i]);
            printf("..");
            print(bounds[i + 1]);
            printf("]");
          }
          if(i + 2 < bounds.size()) {
            printf(", ");
          }
        }
        printf("}");
        break;
      }
      case NodeKind::EXISTS: {
        printf("var ");
        exists_var(r).print();
        printf(":");
        exists_sort(r).print();
        break;
      }
      case NodeKind::APP: print_app(r, top_level); break;
      default: assert(false); break;
    }
  }

  /** Print the formula: the conjunction of the roots. */
  void print() const {
    if(roots_.size() == 0) {
      printf("%% true");
    }
    else if(roots_.size() == 1) {
      print(roots_[0], true);
    }
    else {
      printf("%% ");
      printf("(");
      for(size_t i = 0; i < roots_.size(); ++i) {
        print(roots_[i]);
        if(i + 1 < roots_.size()) {
          printf(" ∧ \n%% ");
        }
      }
      printf(")");
    }
  }

private:
  void print_op(SymID op) const {
    if(is_builtin(op)) {
      printf("%s", string_of_sig(sig_of(op)));
    }
    else {
      printf("%s", op.to_string().c_str());
    }
  }

  void print_app(Ref r, bool top_level) const {
    SymID op = this->op(r);
    auto cs = children(r);
    if(cs.size() == 0) {
      print_op(op);
      return;
    }
    bool builtin = is_builtin(op);
    if(builtin && cs.size() == 1) {
      printf("%s(", string_of_sig(sig_of(op)));
      print(cs[0]);
      printf(")");
      return;
    }
    bool isprefix = !builtin || is_prefix(sig_of(op));
    if(isprefix) {
      print_op(op);
    }
    printf("(");
    for(size_t i = 0; i < cs.size(); ++i) {
      print(cs[i]);
      if(i + 1 < cs.size()) {
        if(!isprefix) {
          printf(" ");
          print_op(op);
          printf(" ");
        }
        else {
          printf(", ");
        }
      }
      if(builtin && sig_of(op) == AND && top_level && i + 1 != cs.size()) {
        printf("\n%% ");
      }
    }
    printf(")");
  }
};

/** A read-only view on a term of a `FormulaArena`, with the accessors of `TFormula`, so that read-only algorithms can be written against both.
 * It holds a reference to its arena: it can be copied but not assigned, and should not outlive the arena. */
template <class Allocator = battery::standard_allocator>
class Term {
public:
  using allocator_type = Allocator;
  using arena_type = FormulaArena<Allocator>;
  using this_type = Term<Allocator>;
  using Existential = battery::tuple<SymID, Sort<Allocator>>;

  /** The kinds of terms, numbered as the alternatives of `TFormula`. */
  static constexpr size_t B = 0;
  static constexpr size_t Z = B + 1;
  static constexpr size_t R = Z + 1;
  static constexpr size_t S = R + 1;
  static constexpr size_t LV = S + 1;
  static constexpr size_t E = LV + 1;
  static constexpr size_t Seq = E + 1;   ///< An application of a built-in symbol.
  static constexpr size_t ESeq = Seq + 1; ///< An application of an extended symbol.

  /** The children of an application, as terms. */
  class Children {
    const arena_type& arena;
    battery::span<const Ref> refs;
  public:
    CUDA Children(const arena_type& arena, battery::span<const Ref> refs): arena(arena), refs(refs) {}
    CUDA size_t size() const { return refs.size(); }
    CUDA bool empty() const { return refs.empty(); }
    CUDA this_type operator[](size_t i) const { return this_type(arena, refs[i]); }
    CUDA battery::span<const Ref> refs_span() const { return refs; }
  };

  /** The intervals of a set, as pairs of terms. */
  class Intervals {
    const arena_type& arena;
    battery::span<const Ref> bounds;
  public:
    CUDA Intervals(const arena_type& arena, battery::span<const Ref> bounds): arena(arena), bounds(bounds) {}
    CUDA size_t size() const { return bounds.size() / 2; }
    CUDA bool empty() const { return bounds.empty(); }
    CUDA battery::tuple<this_type, this_type> operator[](size_t i) const {
      return battery::make_tuple(this_type(arena, bounds[2*i]), this_type(arena, bounds[2*i + 1]));
    }
  };

private:
  const arena_type& arena_;
  Ref ref_;

public:
  CUDA Term(const arena_type& arena, Ref r): arena_(arena), ref_(r) {}
  Term(const this_type&) = default;
  this_type& operator=(const this_type&) = delete;

  CUDA Ref ref() const { return ref_; }
  CUDA const arena_type& arena() const { return arena_; }

  CUDA size_t index() const {
    switch(ref_.tag()) {
      case Ref::BOOL: return B;
      case Ref::INT: return Z;
      case Ref::VAR: return LV;
      case Ref::NODE: break;
    }
    switch(arena_.kind(ref_)) {
      case NodeKind::APP: return ::lala::is_builtin(arena_.op(ref_)) ? Seq : ESeq;
      case NodeKind::SET: return S;
      case NodeKind::EXISTS: return E;
      case NodeKind::BIG_INT: return Z;
      case NodeKind::REAL: return R;
      default: assert(false); return B;
    }
  }

  CUDA bool is(size_t kind) const { return index() == kind; }
  CUDA bool is_true() const { return (is(B) && b()) || (is(Z) && z() != 0); }
  CUDA bool is_false() const { return (is(B) && !b()) || (is(Z) && z() == 0); }
  CUDA logic_int to_z() const { assert(is(B) || is(Z)); return is(B) ? (b() ? 1 : 0) : z(); }
  CUDA bool is_constant() const { return is(B) || is(Z) || is(R) || is(S); }
  CUDA bool is_variable() const { return is(LV); }
  CUDA bool is_unary() const { return is(Seq) && arity() == 1; }
  CUDA bool is_binary() const { return is(Seq) && arity() == 2; }

  CUDA logic_bool b() const { return ref_.boolean(); }
  CUDA logic_int z() const { return arena_.int_value(ref_); }
  CUDA logic_real r() const { return arena_.real(ref_); }
  CUDA SymID lv() const { return ref_.var(); }

  /** APP: the operator, built-in or extended. */
  CUDA SymID op() const { return arena_.op(ref_); }
  CUDA bool is_builtin() const { return ::lala::is_builtin(op()); }
  /** \pre `is(Seq)`. */
  CUDA Sig sig() const { return sig_of(op()); }
  /** \pre `is(ESeq)`: the extended symbol. */
  CUDA SymID esig() const { assert(is(ESeq)); return op(); }
  CUDA size_t arity() const { return arena_.arity(ref_); }
  CUDA Children seq() const { return Children(arena_, arena_.children(ref_)); }
  CUDA this_type seq(size_t i) const { return this_type(arena_, arena_.child(ref_, i)); }
  CUDA Children eseq() const { return seq(); }
  CUDA this_type eseq(size_t i) const { return seq(i); }

  CUDA SymID exists_var() const { return arena_.exists_var(ref_); }
  Sort<Allocator> exists_sort() const { return arena_.exists_sort(ref_); }
  battery::tuple<SymID, Sort<Allocator>> exists() const { return battery::make_tuple(exists_var(), exists_sort()); }

  CUDA Intervals s() const { return Intervals(arena_, arena_.children(ref_)); }

  /** The sort of the term when it can be determined without an environment (as `TFormula::sort`). */
  std::optional<Sort<Allocator>> sort() const {
    using sort_t = Sort<Allocator>;
    switch(index()) {
      case B: return sort_t(sort_t::Bool);
      case Z: return sort_t(sort_t::Int);
      case R: return sort_t(sort_t::Real);
      case S: {
        auto set = s();
        for(size_t i = 0; i < set.size(); ++i) {
          auto subsort = battery::get<0>(set[i]).sort();
          if(!subsort.has_value()) {
            subsort = battery::get<1>(set[i]).sort();
          }
          if(subsort.has_value()) {
            return sort_t(sort_t::Set, std::move(*subsort), arena_.get_allocator());
          }
        }
        break;
      }
      case E: return exists_sort();
      case Seq: {
        auto res = result_sort_of<Allocator>(sig());
        if(res.has_value()) {
          return res;
        }
        for(size_t i = (sig() == ITE ? 1 : 0); i < arity(); ++i) {
          auto subsort = seq(i).sort();
          if(subsort.has_value()) {
            return subsort;
          }
        }
        break;
      }
    }
    return {};
  }

  CUDA bool is_logical() const { return is(Seq) && ::lala::is_logical(sig()); }
  CUDA bool is_predicate() const { return is(Seq) && ::lala::is_predicate(sig()); }
  CUDA bool is_comparison() const { return is(Seq) && is_arithmetic_comparison(sig()); }

  void print() const { arena_.print(ref_, true); }
};

/** Structural equality of two terms (of the same or different arenas). */
template <class Alloc1, class Alloc2>
bool operator==(const Term<Alloc1>& a, const Term<Alloc2>& b) {
  return a.arena().equal(a.ref(), b.arena(), b.ref());
}

template <class Alloc1, class Alloc2>
bool operator!=(const Term<Alloc1>& a, const Term<Alloc2>& b) {
  return !(a == b);
}

/* --- Conversion from and to `TFormula` (for the migration) --- */

template <class Alloc, class Alloc2, class ESig>
Ref from_tformula(const TFormula<Alloc2, ESig>& f, FormulaArena<Alloc>& arena);

/** Copy the term `t` (a `TFormula` or a `Term`) into `arena`. */
template <class Alloc, class Alloc2, class ESig>
Ref copy_into(const TFormula<Alloc2, ESig>& t, FormulaArena<Alloc>& arena) {
  return from_tformula(t, arena);
}

template <class Alloc, class Alloc2>
Ref copy_into(const Term<Alloc2>& t, FormulaArena<Alloc>& arena) {
  return arena.copy_from(t.arena(), t.ref());
}

/** Add `f` to `arena` (without flattening, so that the conversion back gives `f`). */
template <class Alloc, class Alloc2, class ESig>
Ref from_tformula(const TFormula<Alloc2, ESig>& f, FormulaArena<Alloc>& arena) {
  using F = TFormula<Alloc2, ESig>;
  switch(f.index()) {
    case F::B: return Ref::boolean(f.b());
    case F::Z: return arena.make_int(f.z());
    case F::R: return arena.make_real(battery::get<0>(f.r()), battery::get<1>(f.r()));
    case F::LV: return Ref::var(f.lv());
    case F::E: return arena.make_exists(battery::get<0>(f.exists()), battery::get<1>(f.exists()));
    case F::S: {
      battery::vector<Ref, Alloc> bounds(arena.get_allocator());
      bounds.reserve(2 * f.s().size());
      for(int i = 0; i < f.s().size(); ++i) {
        bounds.push_back(from_tformula(battery::get<0>(f.s()[i]), arena));
        bounds.push_back(from_tformula(battery::get<1>(f.s()[i]), arena));
      }
      return arena.make_set(battery::span<const Ref>(bounds.data(), bounds.size()));
    }
    case F::Seq:
    case F::ESeq: {
      const auto& seq = f.is(F::Seq) ? f.seq() : f.eseq();
      battery::vector<Ref, Alloc> cs(arena.get_allocator());
      cs.reserve(seq.size());
      for(int i = 0; i < seq.size(); ++i) {
        cs.push_back(from_tformula(seq[i], arena));
      }
      SymID op = f.is(F::Seq) ? sym_of(f.sig()) : SymID(f.esig().data());
      return arena.make(op, battery::span<const Ref>(cs.data(), cs.size()), false);
    }
    default: assert(false); return Ref();
  }
}

/** Set the roots of `arena` to the conjuncts of `f` (or to `f` if it is not a conjunction). */
template <class Alloc, class Alloc2, class ESig>
void roots_from_tformula(const TFormula<Alloc2, ESig>& f, FormulaArena<Alloc>& arena) {
  using F = TFormula<Alloc2, ESig>;
  arena.clear_roots();
  if(f.is(F::Seq) && f.sig() == AND) {
    for(int i = 0; i < f.seq().size(); ++i) {
      arena.push_root(from_tformula(f.seq(i), arena), false);
    }
  }
  else {
    arena.push_root(from_tformula(f, arena), false);
  }
}

template <class Alloc2 = battery::standard_allocator, class Alloc>
TFormula<Alloc2> to_tformula(const FormulaArena<Alloc>& arena, Ref r) {
  using F = TFormula<Alloc2>;
  switch(r.tag()) {
    case Ref::BOOL: return F::make_bool(r.boolean());
    case Ref::INT: return F::make_z(r.small_int_value());
    case Ref::VAR: return F::make_lvar(r.var());
    case Ref::NODE: break;
  }
  switch(arena.kind(r)) {
    case NodeKind::BIG_INT: return F::make_z(arena.int_value(r));
    case NodeKind::REAL: return F::make_real(arena.real(r));
    case NodeKind::EXISTS: return F::make_exists(arena.exists_var(r), Sort<Alloc2>(arena.exists_sort(r)));
    case NodeKind::SET: {
      auto bounds = arena.children(r);
      logic_set<F> set;
      for(size_t i = 0; i < bounds.size(); i += 2) {
        set.push_back(battery::make_tuple(to_tformula<Alloc2>(arena, bounds[i]), to_tformula<Alloc2>(arena, bounds[i + 1])));
      }
      return F::make_set(std::move(set));
    }
    case NodeKind::APP: {
      auto cs = arena.children(r);
      typename F::Sequence seq;
      seq.reserve(cs.size());
      for(size_t i = 0; i < cs.size(); ++i) {
        seq.push_back(to_tformula<Alloc2>(arena, cs[i]));
      }
      SymID op = arena.op(r);
      if(is_builtin(op)) {
        return F::make_nary(sig_of(op), std::move(seq), false);
      }
      return F::make_nary(battery::string<Alloc2>(op.data()), std::move(seq));
    }
    default: assert(false); return F::make_false();
  }
}

/** The conjunction of the roots of `arena` (`true` if there is none, the root itself if there is one). */
template <class Alloc2 = battery::standard_allocator, class Alloc>
TFormula<Alloc2> to_tformula(const FormulaArena<Alloc>& arena) {
  using F = TFormula<Alloc2>;
  auto roots = arena.roots();
  if(roots.size() == 0) {
    return F::make_true();
  }
  if(roots.size() == 1) {
    return to_tformula<Alloc2>(arena, roots[0]);
  }
  typename F::Sequence seq;
  seq.reserve(roots.size());
  for(size_t i = 0; i < roots.size(); ++i) {
    seq.push_back(to_tformula<Alloc2>(arena, roots[i]));
  }
  return F::make_nary(AND, std::move(seq), false);
}

} // namespace lala

#endif
