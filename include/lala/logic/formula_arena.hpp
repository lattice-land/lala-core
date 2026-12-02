// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_FORMULA_ARENA_HPP
#define LALA_CORE_FORMULA_ARENA_HPP

#include <cstdint>
#include <cstring>
#include <optional>
#include <initializer_list>
#include <string>
#include <type_traits>
#include "battery/vector.hpp"
#include "battery/span.hpp"
#include "battery/tuple.hpp"
#include "sort.hpp"
#include "symbol.hpp"
#include "ast.hpp"

/** A compact representation of formulas.
 *
 * Every term (variable, constant, application, set, existential, ...) is referred to by a `Ref`, 32 bits.
 * Variables, Booleans and small integers are immediate: their value is stored in the `Ref` itself.
 * The other terms are stored in a block of the arena: a header followed by their payload (e.g., the `Ref`s of the children of an application).
 * The `Ref` of such a term holds the offset of its block in the buffer of the arena; blocks start on an 8-byte boundary.
 * Every `Ref` also holds the kind of its term (`TermKind`), so the kind is known without reading the arena.
 *
 * Differently from first-order logic, the existential quantifier does not have a subformula, i.e., we write \f$ \exists{x:Int} \land \exists{y:Int} \land x < y\f$.
 * This semantics comes from "dynamic predicate logic" where a formula is interpreted in a context (here the abstract element).
 *
 * Holding the same `Ref` to a block in several places is free, and the block is shared.
 * Consequently, an in-place edit (`children_mut`, `set_op`) is visible through every `Ref` to that block: only edit blocks you created and did not share. */

namespace lala {

/** The kind of a term, stored in the 3 low bits of every reference (`Ref::kind`), and in the header of every block.
 * The immediate kinds (`BOOL`, `INT`, `VAR`) are stored in the reference itself; the other kinds are stored in a block of a `FormulaArena`. */
enum class TermKind : uint8_t {
  BOOL = 0,     ///< A Boolean, immediate.
  INT = 1,      ///< An integer in `[Ref::MIN_INT, Ref::MAX_INT]`, immediate.
  VAR = 2,      ///< A variable, immediate: the payload is the identifier of its symbol.
  BIG_INT = 3,  ///< An integer outside `[Ref::MIN_INT, Ref::MAX_INT]`. Block payload: an int64 (2 words).
  REAL = 4,     ///< A real number approximated by the interval `[lb, ub]`. Block payload: 2 doubles (4 words).
  SET = 5,      ///< `{l1..u1, ..., ln..un}`. Block payload: `Ref[2n]`, the bounds of the intervals.
  EXISTS = 6,   ///< `var x:sort`. No block payload: `x` and the sort are in the header.
  APP = 7       ///< `op(c1, ..., cn)`, `op` is a built-in (`sig::`) or an extended symbol. Block payload: `Ref[n]`.
};

/** A reference to a term, 32 bits: the kind of the term (`TermKind`, 3 low bits) and a 29-bit payload.
 * Immediate terms are stored in the reference itself: Booleans (`BOOL`), integers in `[MIN_INT, MAX_INT]` (`INT`) and variables (`VAR`, the payload is the identifier of the symbol).
 * Every other term is stored in a block of a `FormulaArena`, and the payload is the offset of the block in the buffer of the arena, in 8-byte units (blocks start on an 8-byte boundary).
 * Hence the kind of a term is known without reading the arena. */
class Ref {
  uint32_t bits;
  CUDA constexpr explicit Ref(uint32_t bits): bits(bits) {}
  CUDA constexpr Ref(TermKind kind, uint32_t payload): bits((payload << 3) | static_cast<uint32_t>(kind)) {}

public:
  static constexpr int32_t MIN_INT = -(1 << 28);
  static constexpr int32_t MAX_INT = (1 << 28) - 1;
  static constexpr uint32_t MAX_PAYLOAD = (1u << 29) - 1;
  /** The maximal offset of a block, in 32-bit words (the arena holds at most 4 GiB). */
  static constexpr size_t MAX_OFFSET = 2 * static_cast<size_t>(MAX_PAYLOAD);

  /** The default reference is `true`. */
  CUDA constexpr Ref(): Ref(TermKind::BOOL, 1) {}

  CUDA static constexpr Ref from_bits(uint32_t b) { return Ref(b); }

  /** A block of kind `kind` at the (even) offset `offset`, in 32-bit words. */
  CUDA static constexpr Ref block(TermKind kind, size_t offset) {
    assert(kind >= TermKind::BIG_INT && offset % 2 == 0 && offset <= MAX_OFFSET);
    return Ref(kind, static_cast<uint32_t>(offset / 2));
  }

  CUDA static constexpr Ref var(SymID x) {
    assert(x.is_valid() && static_cast<uint32_t>(x.id()) <= MAX_PAYLOAD);
    return Ref(TermKind::VAR, static_cast<uint32_t>(x.id()));
  }

  CUDA static constexpr Ref boolean(bool b) {
    return Ref(TermKind::BOOL, static_cast<uint32_t>(b));
  }

  CUDA static constexpr bool fits_inline(logic_int v) {
    return v >= MIN_INT && v <= MAX_INT;
  }

  /** \pre `fits_inline(v)`; use `FormulaArena::make_int` for any integer. */
  CUDA static constexpr Ref small_int(logic_int v) {
    assert(fits_inline(v));
    return Ref((static_cast<uint32_t>(static_cast<int32_t>(v)) << 3) | static_cast<uint32_t>(TermKind::INT));
  }

  CUDA constexpr TermKind kind() const { return static_cast<TermKind>(bits & 7u); }
  CUDA constexpr bool is_block() const { return kind() >= TermKind::BIG_INT; }
  CUDA constexpr bool is_var() const { return kind() == TermKind::VAR; }
  CUDA constexpr bool is_small_int() const { return kind() == TermKind::INT; }
  CUDA constexpr bool is_bool() const { return kind() == TermKind::BOOL; }

  /** The offset of the block in the buffer of its arena, in 32-bit words. */
  CUDA constexpr size_t offset() const { assert(is_block()); return 2 * static_cast<size_t>(bits >> 3); }
  CUDA constexpr SymID var() const { assert(is_var()); return SymID::from_id(static_cast<int>(bits >> 3)); }
  CUDA constexpr bool boolean() const { assert(is_bool()); return (bits >> 3) != 0; }
  /** Arithmetic right shift (defined since C++20) restores the sign. */
  CUDA constexpr logic_int small_int_value() const { assert(is_small_int()); return static_cast<int32_t>(bits) >> 3; }
  CUDA constexpr uint32_t raw() const { return bits; }

  CUDA constexpr bool operator==(const Ref& other) const { return bits == other.bits; }
  CUDA constexpr bool operator!=(const Ref& other) const { return bits != other.bits; }
};

static_assert(sizeof(Ref) == 4);

/** The header of a block, decoded from its first two words: `word0 = kind | n << 3` and `word1 = sym`. */
struct BlockHeader {
  TermKind kind;
  /** APP: the arity. SET: the number of intervals. EXISTS: the code of the sort (4 bits per nesting level, see `FormulaArena`). */
  uint32_t n;
  /** APP: the operator. EXISTS: the variable. */
  SymID sym;
};

/** The intervals of a set `{l1..u1, ..., ln..un}`, read from the bounds stored in its block: `intervals[i]` is the pair `(li, ui)`. */
class SetIntervals {
  battery::span<const Ref> bounds;
public:
  CUDA explicit SetIntervals(battery::span<const Ref> bounds): bounds(bounds) {}
  CUDA size_t size() const { return bounds.size() / 2; }
  CUDA bool empty() const { return bounds.empty(); }
  CUDA battery::tuple<Ref, Ref> operator[](size_t i) const { return battery::make_tuple(bounds[2 * i], bounds[2 * i + 1]); }
};

/** The blocks of a formula, in a single buffer, and the roots of the formula: the formula is the conjunction of its roots (`true` if there is none).
 * Every 32-bit word of the buffer is a `Ref`; the header and the payload of a block are stored as raw bits (`Ref::from_bits`).
 * Hence the children of an application are a real array of `Ref`, and `children()` is a span over the buffer, on the host and on the device.
 * A `Ref` remains valid when the buffer grows, but a span returned by `children()` does not survive a `make*` that reallocates the buffer.
 * `compact()` moves the blocks: only the roots survive it.
 * The construction functions are host-only. */
template <class Allocator = battery::standard_allocator>
class FormulaArena {
public:
  using allocator_type = Allocator;
  using this_type = FormulaArena<Allocator>;
  using sort_type = Sort<Allocator>;
  /** An existential `var x:sort`: the variable and its sort. */
  using Existential = battery::tuple<SymID, sort_type>;

  /** The maximal arity of an application, and maximal number of intervals of a set. */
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

  /** The first word of a block that `compact()` has moved. `BOOL` is never the kind of a block. */
  static constexpr uint32_t FORWARDED = static_cast<uint32_t>(TermKind::BOOL);

  /** Push the header of a block and return the reference to the block; the capacity must have been ensured before.
   * Every block has an even size, so the buffer always has an even size and every block starts on an 8-byte boundary. */
  Ref push_header(TermKind kind, uint32_t n, int sym) {
    assert(fits_n(n));
    assert(words.size() % 2 == 0);
    Ref res = Ref::block(kind, words.size());
    push_word(static_cast<uint32_t>(kind) | (n << 3));
    push_word(static_cast<uint32_t>(sym));
    return res;
  }

  /** An application with an odd number of children is followed by one padding word. */
  void push_padding(size_t n) {
    if(n % 2 == 1) {
      push_word(0);
    }
  }

  /** The size of a block in 32-bit words, padding included (always even). */
  CUDA static size_t size_of(TermKind kind, uint32_t n) {
    switch(kind) {
      case TermKind::APP: return 2 + n + (n % 2);
      case TermKind::SET: return 2 + 2 * static_cast<size_t>(n);
      case TermKind::EXISTS: return 2;
      case TermKind::BIG_INT: return 4;
      case TermKind::REAL: return 6;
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

  /** \return `true` if `n` children (or intervals) fit in the header of a block. */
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

  /** `op(children...)`. If `flatten` and `op` is a built-in associative symbol, the children `op(...)` are merged into the new application. */
  Ref make(SymID op, battery::span<const Ref> children, bool flatten = true) {
    assert(op.is_valid());
    bool merge = flatten && ::lala::is_builtin(op) && is_associative(op);
    size_t n = children.size();
    if(merge) {
      n = 0;
      for(Ref c : children) {
        n += is_app_of(c, op) ? arity(c) : 1;
      }
    }
    // `children` might be a span over `words` (e.g. the children of another application): we compute its position before the buffer is reallocated.
    const Ref* base = words.data();
    bool aliased = words.size() > 0 && children.data() >= base && children.data() < base + words.size();
    size_t alias_offset = aliased ? static_cast<size_t>(children.data() - base) : 0;
    ensure_capacity(words, size_of(TermKind::APP, static_cast<uint32_t>(n)));
    const Ref* src = aliased ? words.data() + alias_offset : children.data();
    Ref res = push_header(TermKind::APP, static_cast<uint32_t>(n), op.id());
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
    push_padding(n);
    return res;
  }

  Ref make(SymID op, std::initializer_list<Ref> children, bool flatten = true) {
    return make(op, battery::span<const Ref>(children.begin(), children.size()), flatten);
  }

  /** A set of intervals, given by their bounds: `bounds = {l1, u1, l2, u2, ...}`. */
  Ref make_set(battery::span<const Ref> bounds) {
    assert(bounds.size() % 2 == 0);
    const Ref* base = words.data();
    bool aliased = words.size() > 0 && bounds.data() >= base && bounds.data() < base + words.size();
    size_t alias_offset = aliased ? static_cast<size_t>(bounds.data() - base) : 0;
    ensure_capacity(words, 2 + bounds.size());
    const Ref* src = aliased ? words.data() + alias_offset : bounds.data();
    Ref res = push_header(TermKind::SET, static_cast<uint32_t>(bounds.size() / 2), 0);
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
    return push_header(TermKind::EXISTS, encode_sort(sort_type(sort, get_allocator())), x.id());
  }

  /** Any integer: immediate if it fits in the reference, otherwise in a block. */
  Ref make_int(logic_int v) {
    if(Ref::fits_inline(v)) {
      return Ref::small_int(v);
    }
    ensure_capacity(words, 4);
    Ref res = push_header(TermKind::BIG_INT, 0, 0);
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    push_word(static_cast<uint32_t>(bits));
    push_word(static_cast<uint32_t>(bits >> 32));
    return res;
  }

  Ref make_real(double lb, double ub) {
    ensure_capacity(words, 6);
    Ref res = push_header(TermKind::REAL, 0, 0);
    for(double d : {lb, ub}) {
      uint64_t bits;
      std::memcpy(&bits, &d, sizeof(bits));
      push_word(static_cast<uint32_t>(bits));
      push_word(static_cast<uint32_t>(bits >> 32));
    }
    return res;
  }

  /** A deep copy of the term `r` of `other` (possibly this arena) into this arena. Shared blocks are copied as many times as they occur. */
  template <class Alloc2>
  Ref copy_from(const FormulaArena<Alloc2>& other, Ref r) {
    if(!r.is_block()) {
      return r;
    }
    switch(r.kind()) {
      case TermKind::BIG_INT: return make_int(other.int_value(r));
      case TermKind::REAL: return make_real(battery::get<0>(other.real(r)), battery::get<1>(other.real(r)));
      case TermKind::EXISTS: return make_exists(other.exists_var(r), other.exists_sort(r));
      case TermKind::SET:
      case TermKind::APP: {
        // The children are read by index: `other` might be this arena, whose buffer can be reallocated by the copies.
        size_t k = other.children(r).size();
        battery::vector<Ref, allocator_type> copied(get_allocator());
        copied.reserve(k);
        for(size_t i = 0; i < k; ++i) {
          copied.push_back(copy_from(other, other.child(r, i)));
        }
        battery::span<const Ref> cs(copied.data(), copied.size());
        return r.kind() == TermKind::SET ? make_set(cs) : make(other.op(r), cs, false);
      }
      default: assert(false); return r;
    }
  }

  /* --- Roots --- */

  /** Add `r` to the conjunction of the roots. If `flatten`, a conjunction `r` is split into several roots. */
  void push_root(Ref r, bool flatten = true) {
    if(flatten && is_app_of(r, sig::AND)) {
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

  CUDA BlockHeader header(Ref r) const {
    uint32_t w0 = word(r.offset());
    return BlockHeader{static_cast<TermKind>(w0 & 7u), w0 >> 3, SymID::from_id(static_cast<int>(word(r.offset() + 1)))};
  }

  CUDA bool is_app(Ref r) const { return r.kind() == TermKind::APP; }
  CUDA bool is_app_of(Ref r, SymID op) const { return is_app(r) && this->op(r) == op; }
  CUDA bool is_set(Ref r) const { return r.kind() == TermKind::SET; }
  CUDA bool is_exists(Ref r) const { return r.kind() == TermKind::EXISTS; }
  CUDA bool is_real(Ref r) const { return r.kind() == TermKind::REAL; }
  /** Integers, immediate or in a block. */
  CUDA bool is_int(Ref r) const { return r.kind() == TermKind::INT || r.kind() == TermKind::BIG_INT; }

  /** APP: the number of children. SET: the number of intervals. */
  CUDA uint32_t arity(Ref r) const { return word(r.offset()) >> 3; }

  /** APP: the operator. */
  CUDA SymID op(Ref r) const { assert(is_app(r)); return SymID::from_id(static_cast<int>(word(r.offset() + 1))); }

  /** APP: its `n` children. SET: the `2n` bounds of its intervals. */
  CUDA battery::span<const Ref> children(Ref r) const {
    BlockHeader h = header(r);
    assert(h.kind == TermKind::APP || h.kind == TermKind::SET);
    size_t k = h.kind == TermKind::SET ? 2 * static_cast<size_t>(h.n) : h.n;
    return battery::span<const Ref>(words.data() + r.offset() + 2, k);
  }

  /** The `i`-th child of the application `r` (or the `i`-th bound of the set `r`). */
  CUDA Ref child(Ref r, size_t i) const { return children(r)[i]; }

  /** A descendant of `r`: `child(r, i, j, ...)` is `child(child(r, i), j, ...)`, e.g., `child(r, 1, 0)` is the first child of the second child of `r`. */
  template <class... Is>
    requires (std::is_integral_v<Is> && ...)
  CUDA Ref child(Ref r, size_t i, size_t j, Is... is) const {
    return child(child(r, i), j, is...);
  }

  /** SET: its intervals. */
  CUDA SetIntervals set_intervals(Ref r) const { assert(is_set(r)); return SetIntervals(children(r)); }

  /** APP: `true` if the operator is a built-in symbol (`sig::`), whose meaning is known. */
  CUDA bool is_builtin(Ref r) const { return is_app(r) && ::lala::is_builtin(op(r)); }
  /** An application of a built-in symbol to one argument: its callers dispatch on the meaning of the symbol. */
  CUDA bool is_unary(Ref r) const { return is_builtin(r) && arity(r) == 1; }
  /** An application of a built-in symbol to two arguments: its callers dispatch on the meaning of the symbol. */
  CUDA bool is_binary(Ref r) const { return is_builtin(r) && arity(r) == 2; }

  /** A Boolean, an integer, a real number or a set. */
  CUDA bool is_constant(Ref r) const { return r.is_bool() || is_int(r) || is_real(r) || is_set(r); }
  /** `true`, or an integer different from 0. */
  CUDA bool is_true(Ref r) const { return (r.is_bool() && r.boolean()) || (is_int(r) && int_value(r) != 0); }
  /** `false`, or the integer 0. */
  CUDA bool is_false(Ref r) const { return (r.is_bool() && !r.boolean()) || (is_int(r) && int_value(r) == 0); }
  /** \pre A Boolean (`false` is 0, `true` is 1) or an integer. */
  CUDA logic_int to_z(Ref r) const {
    assert(r.is_bool() || is_int(r));
    return r.is_bool() ? (r.boolean() ? 1 : 0) : int_value(r);
  }

  CUDA SymID exists_var(Ref r) const { assert(is_exists(r)); return header(r).sym; }
  CUDA uint32_t exists_sort_code(Ref r) const { assert(is_exists(r)); return arity(r); }
  sort_type exists_sort(Ref r) const { return decode_sort(exists_sort_code(r), get_allocator()); }
  Existential exists(Ref r) const { return battery::make_tuple(exists_var(r), exists_sort(r)); }

  /** The sort of the term `r` when it can be determined without an environment: never for a variable or an extended symbol. */
  std::optional<sort_type> sort(Ref r) const {
    switch(r.kind()) {
      case TermKind::BOOL: return sort_type(sort_type::Bool);
      case TermKind::INT:
      case TermKind::BIG_INT: return sort_type(sort_type::Int);
      case TermKind::REAL: return sort_type(sort_type::Real);
      case TermKind::VAR: return {};
      case TermKind::EXISTS: return exists_sort(r);
      case TermKind::SET: {
        for(Ref bound : children(r)) {
          auto subsort = sort(bound);
          if(subsort.has_value()) {
            return sort_type(sort_type::Set, std::move(*subsort), get_allocator());
          }
        }
        return {};
      }
      case TermKind::APP: {
        SymID f = op(r);
        if(!::lala::is_builtin(f)) {
          return {};
        }
        auto res = result_sort_of<Allocator>(f);
        if(res.has_value()) {
          return res;
        }
        for(size_t i = (f == sig::ITE ? 1 : 0); i < arity(r); ++i) {
          auto subsort = sort(child(r, i));
          if(subsort.has_value()) {
            return subsort;
          }
        }
        return {};
      }
    }
    return {};
  }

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

  /** The number of bytes of the blocks (the roots are not included). */
  CUDA size_t bytes() const { return words.size() * sizeof(Ref); }
  CUDA size_t capacity_bytes() const { return words.capacity() * sizeof(Ref); }
  CUDA size_t roots_bytes() const { return roots_.size() * sizeof(Ref); }

  /* --- In-place edits (pre: the block is not shared) --- */

  /** Overwrite the children of an application (or the bounds of a set); a child can be replaced by any `Ref`. */
  CUDA battery::span<Ref> children_mut(Ref r) {
    BlockHeader h = header(r);
    assert(h.kind == TermKind::APP || h.kind == TermKind::SET);
    size_t k = h.kind == TermKind::SET ? 2 * static_cast<size_t>(h.n) : h.n;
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

  /** Keep only the blocks reachable from the roots, move them, and update the roots.
   * A block shared by several parents stays shared. Every `Ref` held outside the roots is invalidated.
   * The reachable blocks are copied into a new buffer (Cheney's algorithm), each copied block leaving a forwarding marker in the old buffer. */
  void compact() {
    battery::vector<Ref, allocator_type> to(get_allocator());
    auto forward = [&](Ref r) -> Ref {
      if(!r.is_block()) {
        return r;
      }
      size_t o = r.offset();
      uint32_t w0 = words[o].raw();
      if((w0 & 7u) == FORWARDED) {
        return words[o + 1];
      }
      size_t size = size_of(static_cast<TermKind>(w0 & 7u), w0 >> 3);
      ensure_capacity(to, size);
      Ref moved = Ref::block(r.kind(), to.size());
      for(size_t i = 0; i < size; ++i) {
        to.push_back(words[o + i]);
      }
      words[o] = Ref::from_bits(FORWARDED);
      words[o + 1] = moved;
      return moved;
    };
    for(size_t i = 0; i < roots_.size(); ++i) {
      roots_[i] = forward(roots_[i]);
    }
    size_t scan = 0;
    while(scan < to.size()) {
      uint32_t w0 = to[scan].raw();
      TermKind k = static_cast<TermKind>(w0 & 7u);
      uint32_t n = w0 >> 3;
      if(k == TermKind::APP || k == TermKind::SET) {
        size_t num_children = k == TermKind::SET ? 2 * static_cast<size_t>(n) : n;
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
    if(a.kind() != b.kind()) {
      return false;
    }
    if(!a.is_block()) {
      return a == b;
    }
    BlockHeader ha = header(a);
    BlockHeader hb = other.header(b);
    if(ha.kind != hb.kind || ha.n != hb.n) {
      return false;
    }
    switch(ha.kind) {
      case TermKind::APP:
      case TermKind::SET: {
        if(ha.kind == TermKind::APP && ha.sym != hb.sym) {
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
      case TermKind::EXISTS: return ha.sym == hb.sym;
      case TermKind::BIG_INT: return int_value(a) == other.int_value(b);
      case TermKind::REAL: return real(a) == other.real(b);
      default: assert(false); return false;
    }
  }

  bool equal(Ref a, Ref b) const { return equal(a, *this, b); }

  /** Print `r` (prefixed by `% ` if `top_level`, as a comment in the output of a solver). */
  void print(Ref r, bool top_level = false) const {
    if(top_level) {
      printf("%% ");
    }
    switch(r.kind()) {
      case TermKind::BOOL: printf("%s", r.boolean() ? "true" : "false"); break;
      case TermKind::INT: printf("%lld", r.small_int_value()); break;
      case TermKind::VAR: r.var().print(); break;
      case TermKind::BIG_INT: printf("%lld", int_value(r)); break;
      case TermKind::REAL: {
        auto [lb, ub] = real(r);
        if(lb == ub) { printf("%.50lf", lb); }
        else { printf("[%.50lf..%.50lf]", lb, ub); }
        break;
      }
      case TermKind::SET: {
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
      case TermKind::EXISTS: {
        printf("var ");
        exists_var(r).print();
        printf(":");
        exists_sort(r).print();
        break;
      }
      case TermKind::APP: print_app(r, top_level); break;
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
    if(::lala::is_builtin(op)) {
      printf("%s", string_of_sig(op));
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
    bool builtin = ::lala::is_builtin(op);
    if(builtin && cs.size() == 1) {
      printf("%s(", string_of_sig(op));
      print(cs[0]);
      printf(")");
      return;
    }
    bool isprefix = !builtin || is_prefix(op);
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
      if(builtin && op == sig::AND && top_level && i + 1 != cs.size()) {
        printf("\n%% ");
      }
    }
    printf(")");
  }
};

/** A read-only view on a term of a `FormulaArena`, with the accessors of a tree of terms (`index`, `seq`, `sig`, ...) on which the read-only algorithms are written.
 * It holds a reference to its arena: it can be copied but not assigned, and should not outlive the arena. */
template <class Allocator = battery::standard_allocator>
class Term {
public:
  using allocator_type = Allocator;
  using arena_type = FormulaArena<Allocator>;
  using this_type = Term<Allocator>;
  using Existential = battery::tuple<SymID, Sort<Allocator>>;

  /** The kinds of terms. */
  static constexpr size_t B = 0;
  static constexpr size_t Z = B + 1;
  static constexpr size_t R = Z + 1;
  static constexpr size_t S = R + 1;
  static constexpr size_t LV = S + 1;
  static constexpr size_t E = LV + 1;
  static constexpr size_t Seq = E + 1;   ///< An application of a symbol, built-in or extended (see `is_builtin`).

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
    switch(ref_.kind()) {
      case TermKind::BOOL: return B;
      case TermKind::INT:
      case TermKind::BIG_INT: return Z;
      case TermKind::VAR: return LV;
      case TermKind::REAL: return R;
      case TermKind::SET: return S;
      case TermKind::EXISTS: return E;
      case TermKind::APP: return Seq;
    }
    return B;
  }

  CUDA bool is(size_t kind) const { return index() == kind; }
  CUDA bool is_true() const { return (is(B) && b()) || (is(Z) && z() != 0); }
  CUDA bool is_false() const { return (is(B) && !b()) || (is(Z) && z() == 0); }
  CUDA logic_int to_z() const { assert(is(B) || is(Z)); return is(B) ? (b() ? 1 : 0) : z(); }
  CUDA bool is_constant() const { return is(B) || is(Z) || is(R) || is(S); }
  CUDA bool is_variable() const { return is(LV); }
  /** An application of a built-in symbol to one argument: its callers dispatch on the meaning of the symbol. */
  CUDA bool is_unary() const { return is(Seq) && is_builtin() && arity() == 1; }
  /** An application of a built-in symbol to two arguments: its callers dispatch on the meaning of the symbol. */
  CUDA bool is_binary() const { return is(Seq) && is_builtin() && arity() == 2; }

  CUDA logic_bool b() const { return ref_.boolean(); }
  CUDA logic_int z() const { return arena_.int_value(ref_); }
  CUDA logic_real r() const { return arena_.real(ref_); }
  CUDA SymID lv() const { return ref_.var(); }

  /** \pre `is(Seq)`: the operator, built-in or extended, as a symbol (e.g., to read its name). */
  CUDA SymID op() const { return arena_.op(ref_); }
  /** \pre `is(Seq)`: `true` if the operator is a built-in symbol, whose meaning is known. */
  CUDA bool is_builtin() const { return ::lala::is_builtin(op()); }
  CUDA size_t arity() const { return arena_.arity(ref_); }
  CUDA Children seq() const { return Children(arena_, arena_.children(ref_)); }
  CUDA this_type seq(size_t i) const { return this_type(arena_, arena_.child(ref_, i)); }

  CUDA SymID exists_var() const { return arena_.exists_var(ref_); }
  Sort<Allocator> exists_sort() const { return arena_.exists_sort(ref_); }
  battery::tuple<SymID, Sort<Allocator>> exists() const { return battery::make_tuple(exists_var(), exists_sort()); }

  CUDA Intervals s() const { return Intervals(arena_, arena_.children(ref_)); }

  /** The sort of the term when it can be determined without an environment. */
  std::optional<Sort<Allocator>> sort() const { return arena_.sort(ref_); }

  CUDA bool is_logical() const { return is(Seq) && ::lala::is_logical(op()); }
  CUDA bool is_predicate() const { return is(Seq) && ::lala::is_predicate(op()); }
  CUDA bool is_comparison() const { return is(Seq) && is_arithmetic_comparison(op()); }

  void print() const { arena_.print(ref_, true); }
};

/** Copy the term `t` (of another arena) into `arena`. */
template <class Alloc, class Alloc2>
Ref copy_into(const Term<Alloc2>& t, FormulaArena<Alloc>& arena) {
  return arena.copy_from(t.arena(), t.ref());
}

} // namespace lala

#endif
