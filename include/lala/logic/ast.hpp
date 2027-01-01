// Copyright 2021 Pierre Talbot

#ifndef LALA_CORE_AST_HPP
#define LALA_CORE_AST_HPP

/** The logic of lattice land: the symbols (`SymID`, `SymbolTable`), the sorted signature of the built-in symbols (`sig::`),
 * and the formulas, whose terms (`Term`) are stored in a `FormulaArena`. */

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <optional>
#include <unordered_map>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>
#include "battery/utility.hpp"
#include "battery/vector.hpp"
#include "battery/string.hpp"
#include "battery/tuple.hpp"
#include "battery/variant.hpp"
#include "battery/shared_ptr.hpp"
#include "battery/unique_ptr.hpp"
#include "battery/span.hpp"
#include "sort.hpp"

#ifdef _WINDOWS
# undef DIFFERENCE // Avoid clash with #define in WinUser.h
# undef IN         // Avoid clash with #define in ntdef.h
#endif

/* ------------------------------------------------------------------------------------------- *
 * 1. Symbols
 * ------------------------------------------------------------------------------------------- */

namespace lala {

/** The identifiers `0..NUM_BUILTIN_SYMBOLS-1` are reserved for the built-in function and predicate symbols (the constants of `sig` in `ast.hpp`).
 * They are anonymous: no variable or extended symbol can have the same identifier. */
inline constexpr int NUM_BUILTIN_SYMBOLS = 88;

/** The table of the symbols, shared by the whole process.
 * The identifiers of the symbols are dense: they are given in increasing order, starting from 0.
 * A symbol is either named (`intern`), or anonymous (`fresh`), e.g. a temporary variable introduced by a transformation.
 * An anonymous symbol takes no space in the table, which only stores the named symbols:
 *   - name -> identifier in O(1), by hashing;
 *   - identifier -> name in O(log n), by a binary search in `named`, which is sorted because identifiers only grow.
 * Each name is stored once: the keys of `ids` are the only copies of the names, and `named` points to them.
 * The nodes of a `std::unordered_map` are never moved (not even when the table is rehashed), hence these pointers remain valid.
 * The table is only used on the host (not on the GPU), and it is not thread-safe.
 * The symbols are never removed. */
class SymbolTable {
  std::unordered_map<std::string, int> ids;
  /** The named symbols, sorted by identifier. */
  std::vector<std::pair<int, const std::string*>> named;
  int next_id;

  SymbolTable(): next_id(NUM_BUILTIN_SYMBOLS) {}

  std::vector<std::pair<int, const std::string*>>::const_iterator find_named(int id) const {
    auto it = std::lower_bound(named.begin(), named.end(), id,
      [](const std::pair<int, const std::string*>& p, int id) { return p.first < id; });
    if(it != named.end() && it->first == id) {
      return it;
    }
    return named.end();
  }

public:
  SymbolTable(const SymbolTable&) = delete;
  SymbolTable& operator=(const SymbolTable&) = delete;

  static SymbolTable& instance() {
    static SymbolTable table;
    return table;
  }

  /** \return The identifier of `name`, which is added to the table if it is not already in it. */
  int intern(const std::string& name) {
    auto [it, inserted] = ids.try_emplace(name, next_id);
    if(inserted) {
      named.emplace_back(next_id, &it->first);
      ++next_id;
    }
    return it->second;
  }

  /** \return The identifier of a new anonymous symbol, which has no name and takes no space in the table. */
  int fresh() {
    return next_id++;
  }

  /** \return The identifier of `name` if it is in the table (without adding it). An anonymous symbol is never found. */
  std::optional<int> find(const std::string& name) const {
    auto it = ids.find(name);
    if(it != ids.end()) {
      return it->second;
    }
    return {};
  }

  /** \return `true` if `id` is the identifier of a named symbol. */
  bool is_named(int id) const {
    return find_named(id) != named.end();
  }

  /** \pre `is_named(id)`. */
  const std::string& name(int id) const {
    auto it = find_named(id);
    assert(it != named.end());
    return *it->second;
  }

  /** \return The number of identifiers given so far, named and anonymous. */
  size_t size() const {
    return static_cast<size_t>(next_id);
  }

  /** \return The number of named symbols. */
  size_t num_named() const {
    return named.size();
  }
};

/** A symbol is the name of a logical variable, represented by its identifier in the `SymbolTable`.
 * A symbol can be anonymous (see `fresh`): it has an identifier but no name, which saves memory for the many temporary variables.
 * Comparing and copying symbols is constant time, and they can be used on the GPU.
 * The constructors from strings, `fresh`, `is_named`, `data`, `str` and `to_string` are only available on the host, as they use the `SymbolTable`. */
class SymID {
  int id_;

public:
  /** An invalid symbol. */
  CUDA constexpr SymID(): id_(-1) {}

  /** Intern `name` in the `SymbolTable`. */
  SymID(const char* name): id_(SymbolTable::instance().intern(std::string(name))) {}
  SymID(const std::string& name): id_(SymbolTable::instance().intern(name)) {}
  template <class Alloc>
  SymID(const battery::string<Alloc>& name): SymID(name.data()) {}

  constexpr SymID(const SymID&) = default;
  constexpr SymID& operator=(const SymID&) = default;

  /** \return A new anonymous symbol. */
  static SymID fresh() {
    return SymID::from_id(SymbolTable::instance().fresh());
  }

  /** \return The symbol of `name` if `name` is in the `SymbolTable` (without adding it). */
  static std::optional<SymID> find(const char* name) {
    auto id = SymbolTable::instance().find(std::string(name));
    if(id.has_value()) {
      return SymID::from_id(*id);
    }
    return {};
  }

  CUDA static constexpr SymID from_id(int id) {
    SymID s;
    s.id_ = id;
    return s;
  }

  CUDA constexpr int id() const { return id_; }
  CUDA constexpr bool is_valid() const { return id_ >= 0; }

  /** An opaque view of the identifier: it makes `switch(op) { case sig::ZADD: ... }` possible, without converting a symbol to an integer anywhere else. */
  enum class Id : int {};
  CUDA constexpr operator Id() const { return static_cast<Id>(id_); }

  /** \return `true` if the symbol has a name, `false` if it is anonymous (see `fresh`). */
  bool is_named() const {
    return is_valid() && SymbolTable::instance().is_named(id_);
  }

  /** The name of the symbol. \pre `is_named()`. */
  const char* data() const {
    return str().c_str();
  }

  /** The name of the symbol. \pre `is_named()`. */
  const std::string& str() const {
    assert(is_named());
    return SymbolTable::instance().name(id_);
  }

  /** The name of the symbol, or `_<id>` if it is anonymous. */
  std::string to_string() const {
    if(!is_valid()) {
      return "<invalid symbol>";
    }
    if(is_named()) {
      return str();
    }
    return "_" + std::to_string(id_);
  }

  CUDA void print() const {
    #ifdef __CUDA_ARCH__
      printf("#%d", id_);
    #else
      printf("%s", to_string().c_str());
    #endif
  }
};

CUDA constexpr inline bool operator==(const SymID& a, const SymID& b) { return a.id() == b.id(); }
CUDA constexpr inline bool operator!=(const SymID& a, const SymID& b) { return a.id() != b.id(); }
CUDA constexpr inline bool operator<(const SymID& a, const SymID& b) { return a.id() < b.id(); }
CUDA constexpr inline bool operator<=(const SymID& a, const SymID& b) { return a.id() <= b.id(); }
CUDA constexpr inline bool operator>(const SymID& a, const SymID& b) { return a.id() > b.id(); }
CUDA constexpr inline bool operator>=(const SymID& a, const SymID& b) { return a.id() >= b.id(); }

} // namespace lala

/** Hashing a symbol is hashing its identifier, so `SymID` can be the key of a `std::unordered_map`. */
template <>
struct std::hash<lala::SymID> {
  size_t operator()(const lala::SymID& s) const noexcept {
    return std::hash<int>{}(s.id());
  }
};

/* ------------------------------------------------------------------------------------------- *
 * 2. The signature: the built-in function and predicate symbols
 * ------------------------------------------------------------------------------------------- */

namespace lala {

/** The kind of interpretation operations. */
enum class IKind {
  ASK,
  TELL
};

/** We call an "abstract variable" the representation of a logical variable in an abstract domain.
It is a pair of integers `(aty, vid)` where `aty` is the UID of the abstract element and `vid` is an internal identifier of the variable inside the abstract element.
The mapping between logical variables and abstract variables is maintained in an environment (see `env.hpp`).
An abstract variable always has a single name (or no name if it is not explicitly represented in the initial formula).
But a logical variable can be represented by several abstract variables when the variable occurs in different abstract elements. */
class AVar {
  int value;
public:
  CUDA constexpr AVar(): value(-1) {}
  constexpr AVar(const AVar&) = default;
  constexpr AVar(AVar&&) = default;
  constexpr AVar& operator=(const AVar&) = default;
  constexpr AVar& operator=(AVar&&) = default;
  CUDA constexpr bool operator==(const AVar& other) const {
    return value == other.value;
  }
  CUDA constexpr bool operator!=(const AVar& other) const {
    return value != other.value;
  }

  CUDA constexpr AVar(AType atype, int var_id): value((var_id << 5) | atype) {
    assert(atype >= 0);
    assert(var_id >= 0);
    assert(atype < (1 << 5));
    assert(var_id < (1 << 26));
  }
  CUDA constexpr AVar(AType atype, size_t var_id): AVar(atype, static_cast<int>(var_id)) {}

  CUDA constexpr bool is_untyped() const {
    return value == -1;
  }

  CUDA constexpr int aty() const {
    return is_untyped() ? -1 : (value & ((1 << 5) - 1));
  }

  CUDA constexpr int vid() const {
    return is_untyped() ? -1 : value >> 5;
  }

  CUDA constexpr void type_as(AType aty) {
    value = (vid() << 5) | aty;
  }
};

/** A first-order signature is a triple \f$ (X, F, P) \f$ where \f$ X \f$ is the set of variables, \f$ F \f$ the set of function symbols and \f$ P \f$ the set of predicates.
  Variables, functions and predicates are all symbols (see `SymID`); the built-in functions and predicates are the constants of the namespace `sig` below.
  For programming conveniency, we suppose that logical connectors are included in the set of predicates and thus are in the signature as well.
  Finally, function symbols and predicates are at the "same level".
  Hence a predicate can occur as the argument of a function (after conversion with `sig::BOOL2INT`), which is convenient when modelling, consider for example a cardinality constraint: \f$ (\mathit{bool2int}(x > 4) + \mathit{bool2int}(y < 4) + \mathit{bool2int}(z = 3)) \neq 2 \f$.

  The signature is sorted (see `Sort`), and there are two kinds of symbols:
    * Monomorphic symbols, whose sorts are fixed by their names. Arithmetic symbols are prefixed by their carrier: `Z` for integers (e.g., `sig::ZADD`) and `R` for real numbers (e.g., `sig::RADD`).
    * Polymorphic symbols, which are not prefixed: the comparisons `sig::EQ`, `sig::NEQ`, `sig::LEQ`, `sig::GEQ`, `sig::LT`, `sig::GT`, the set symbols and `sig::ITE`.
      Polymorphic comparisons are used over sets (lexicographic ordering) but could eventually be used for any sort.
  There is no implicit coercion between sorts: we use the conversion symbols `sig::FLOOR`, `sig::CEIL`, `sig::TRUNC`, `sig::INT2REAL`, `sig::BOOL2INT` and `sig::INT2BOOL`.

  Division and modulus are defined as usual over continuous domains such as rational and real numbers.
  However, it gets more tricky when defined over discrete domains such as integers and floating-point numbers, since there is not a single definition of division and modulus.
  The various kinds of discrete divisions are explained in (Leijend D. (2003). Division and Modulus for Computer Scientists), and we add four of those definitions to the logical signature.
  There are several use-cases of modulus and division:
    * If you write a constraint model, you probably want to use euclidean division and modulus (sig::ZEDIV, sig::ZEMOD) as this is the most "mathematical" definition.
    * If you intend to model the semantics of a programming language, you should use the same kind of division as the one present in your programming language (most likely truncated division).

  The built-in symbols have the identifiers `0..NUM_BUILTIN_SYMBOLS-1` in the `SymbolTable`; their meaning is known.
  Any other symbol used as an operator is an extended symbol (e.g., the search annotation `search`), whose meaning is left to the abstract domains: the predicates below (`is_logical`, `is_predicate`, ...) are false on it.
  The constants are always written qualified (`sig::ZADD`), and a `switch` on a symbol takes them as labels (`case sig::ZADD:`).
 */
/** The built-in symbols are used in host and device code.
 * Device code cannot refer to a host `constexpr` variable of class type, so in the device compilation pass they are `__device__` constants.
 * Without relocatable device code, a `__device__` variable cannot be `inline`: there, each translation unit has its own copy (namespace-scope `constexpr` variables have internal linkage). */
#ifdef __CUDA_ARCH__
  #define LALA_SYMBOL_CONSTANT __device__ constexpr
#else
  #define LALA_SYMBOL_CONSTANT inline constexpr
#endif

namespace sig {
  /** Unary integer arithmetic function symbols. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID ZNEG = SymID::from_id(0);
  LALA_SYMBOL_CONSTANT SymID ZABS = SymID::from_id(1);
  ///@}
  /** Binary integer arithmetic function symbols. The exponent of `sig::ZPOW` must be positive. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID ZADD = SymID::from_id(2);
  LALA_SYMBOL_CONSTANT SymID ZSUB = SymID::from_id(3);
  LALA_SYMBOL_CONSTANT SymID ZMUL = SymID::from_id(4);
  LALA_SYMBOL_CONSTANT SymID ZPOW = SymID::from_id(5);
  LALA_SYMBOL_CONSTANT SymID ZMIN = SymID::from_id(6);
  LALA_SYMBOL_CONSTANT SymID ZMAX = SymID::from_id(7);
  ///@}
  /** Truncated division, present in most programming languages, is defined as \f$ a\,\mathbf{tdiv}\,b = \mathit{trunc}(a/b) \f$, i.e., it rounds towards zero. Modulus is defined as \f$ a\,\mathbf{tmod}\,b = a - b * (a\,\mathbf{tdiv}\,b) \f$. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID ZTDIV = SymID::from_id(8);
  LALA_SYMBOL_CONSTANT SymID ZTMOD = SymID::from_id(9);
  ///@}
  /** Floor division (Knuth D. (1972). The Art of Computer Programming, Vol 1, Fundamental Algorithms), is defined as \f$ a\,\mathbf{fdiv}\,b = \lfloor a/b \rfloor \f$, i.e., it rounds towards negative infinity. Modulus is defined as \f$ a\,\mathbf{fmod}\,b = a - b * (a\,\mathbf{fdiv}\,b) \f$. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID ZFDIV = SymID::from_id(10);
  LALA_SYMBOL_CONSTANT SymID ZFMOD = SymID::from_id(11);
  ///@}
  /** Ceil division is defined as \f$ a\,\mathbf{cdiv}\,b = \lceil a/b \rceil \f$. Modulus is defined as \f$ a\,\mathbf{cmod}\,b = a - b * (a\,\mathbf{cdiv}\,b) \f$. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID ZCDIV = SymID::from_id(12);
  LALA_SYMBOL_CONSTANT SymID ZCMOD = SymID::from_id(13);
  ///@}
  /** Euclidean division (Boute T. R. (1992). The Euclidean definition of the functions div and mod). The properties satisfy by this division are: (1) \f$ a\,\mathbf{ediv}\,b \in \mathbb{Z} \f$, (2) \f$ a = b * (a\,\mathbf{ediv}\,b) + (a\,\mathbf{emod}\,b) \f$ and (3) \f$ 0 \leq a\,\mathbf{emod}\,b < |b|\f$. Further, note that Euclidean division satisfies \f$ a\,\mathbf{ediv}\,(-b) = -(a\,\mathbf{ediv}\,b) \f$ and \f$ a\,\mathbf{emod}\,(-b) = a\,\mathbf{emod}\,b \f$. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID ZEDIV = SymID::from_id(14);
  LALA_SYMBOL_CONSTANT SymID ZEMOD = SymID::from_id(15);
  ///@}
  /** Unary real arithmetic function symbols. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID RNEG = SymID::from_id(16);
  LALA_SYMBOL_CONSTANT SymID RABS = SymID::from_id(17);
  ///@}
  /** Binary real arithmetic function symbols. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID RADD = SymID::from_id(18);
  LALA_SYMBOL_CONSTANT SymID RSUB = SymID::from_id(19);
  LALA_SYMBOL_CONSTANT SymID RMUL = SymID::from_id(20);
  LALA_SYMBOL_CONSTANT SymID RPOW = SymID::from_id(21);
  LALA_SYMBOL_CONSTANT SymID RMIN = SymID::from_id(22);
  LALA_SYMBOL_CONSTANT SymID RMAX = SymID::from_id(23);
  ///@}
  /** Division over real numbers. */
  LALA_SYMBOL_CONSTANT SymID RDIV = SymID::from_id(24);
  /** Square root, natural exponential and natural logarithm function symbols. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID RSQRT = SymID::from_id(25);
  LALA_SYMBOL_CONSTANT SymID REXP = SymID::from_id(26);
  LALA_SYMBOL_CONSTANT SymID RLN = SymID::from_id(27);
  ///@}
  /** nth root (the index is an integer) and logarithm to base (both binary function symbols). */
  ///@{
  LALA_SYMBOL_CONSTANT SymID RNROOT = SymID::from_id(28);
  LALA_SYMBOL_CONSTANT SymID RLOG = SymID::from_id(29);
  ///@}
  /** Trigonometric unary function symbols. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID RSIN = SymID::from_id(30);
  LALA_SYMBOL_CONSTANT SymID RCOS = SymID::from_id(31);
  LALA_SYMBOL_CONSTANT SymID RTAN = SymID::from_id(32);
  LALA_SYMBOL_CONSTANT SymID RASIN = SymID::from_id(33);
  LALA_SYMBOL_CONSTANT SymID RACOS = SymID::from_id(34);
  LALA_SYMBOL_CONSTANT SymID RATAN = SymID::from_id(35);
  LALA_SYMBOL_CONSTANT SymID RSINH = SymID::from_id(36);
  LALA_SYMBOL_CONSTANT SymID RCOSH = SymID::from_id(37);
  LALA_SYMBOL_CONSTANT SymID RTANH = SymID::from_id(38);
  LALA_SYMBOL_CONSTANT SymID RASINH = SymID::from_id(39);
  LALA_SYMBOL_CONSTANT SymID RACOSH = SymID::from_id(40);
  LALA_SYMBOL_CONSTANT SymID RATANH = SymID::from_id(41);
  ///@}
  /** Conversions from real to integer. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID FLOOR = SymID::from_id(42);
  LALA_SYMBOL_CONSTANT SymID CEIL = SymID::from_id(43);
  LALA_SYMBOL_CONSTANT SymID TRUNC = SymID::from_id(44);
  ///@}
  /** Conversion from integer to real. */
  LALA_SYMBOL_CONSTANT SymID INT2REAL = SymID::from_id(45);
  /** Conversion from Boolean to integer (false is 0 and true is 1). */
  LALA_SYMBOL_CONSTANT SymID BOOL2INT = SymID::from_id(46);
  /** Conversion from integer to Boolean (0 is false, and any other integer is true). */
  LALA_SYMBOL_CONSTANT SymID INT2BOOL = SymID::from_id(47);
  /** Set functions. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID UNION = SymID::from_id(48);
  LALA_SYMBOL_CONSTANT SymID INTERSECTION = SymID::from_id(49);
  LALA_SYMBOL_CONSTANT SymID DIFFERENCE = SymID::from_id(50);
  LALA_SYMBOL_CONSTANT SymID SYMMETRIC_DIFFERENCE = SymID::from_id(51);
  LALA_SYMBOL_CONSTANT SymID COMPLEMENT = SymID::from_id(52);
  ///@}
  /** Set inclusion predicates. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID SUBSET = SymID::from_id(53);
  LALA_SYMBOL_CONSTANT SymID SUBSETEQ = SymID::from_id(54);
  LALA_SYMBOL_CONSTANT SymID SUPSET = SymID::from_id(55);
  LALA_SYMBOL_CONSTANT SymID SUPSETEQ = SymID::from_id(56);
  ///@}
  /** Set membership predicate. */
  LALA_SYMBOL_CONSTANT SymID IN = SymID::from_id(57);
  /** Cardinality function from set to integer. */
  LALA_SYMBOL_CONSTANT SymID CARD = SymID::from_id(58);
  /** Unary function performing the convex hull of a set, e.g., \f$ \mathit{hull}(s) = \{x \;|\; \mathit{min}(s) \leq x \leq \mathit{max}(s) \} \f$. */
  LALA_SYMBOL_CONSTANT SymID HULL = SymID::from_id(59);
  /** Unary predicate, requiring \f$ s = \mathit{hull}(s) \f$. */
  LALA_SYMBOL_CONSTANT SymID CONVEX = SymID::from_id(60);
  /** Integer comparison predicates. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID ZEQ = SymID::from_id(61);
  LALA_SYMBOL_CONSTANT SymID ZNEQ = SymID::from_id(62);
  LALA_SYMBOL_CONSTANT SymID ZLEQ = SymID::from_id(63);
  LALA_SYMBOL_CONSTANT SymID ZGEQ = SymID::from_id(64);
  LALA_SYMBOL_CONSTANT SymID ZLT = SymID::from_id(65);
  LALA_SYMBOL_CONSTANT SymID ZGT = SymID::from_id(66);
  ///@}
  /** Real comparison predicates. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID REQ = SymID::from_id(67);
  LALA_SYMBOL_CONSTANT SymID RNEQ = SymID::from_id(68);
  LALA_SYMBOL_CONSTANT SymID RLEQ = SymID::from_id(69);
  LALA_SYMBOL_CONSTANT SymID RGEQ = SymID::from_id(70);
  LALA_SYMBOL_CONSTANT SymID RLT = SymID::from_id(71);
  LALA_SYMBOL_CONSTANT SymID RGT = SymID::from_id(72);
  ///@}
  /** Polymorphic comparison predicates. When applied to sets, the ordering is the lexicographic ordering of the sorted sets according to the underlying natural ordering of the elements. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID EQ = SymID::from_id(73);
  LALA_SYMBOL_CONSTANT SymID NEQ = SymID::from_id(74);
  LALA_SYMBOL_CONSTANT SymID LEQ = SymID::from_id(75);
  LALA_SYMBOL_CONSTANT SymID GEQ = SymID::from_id(76);
  LALA_SYMBOL_CONSTANT SymID LT = SymID::from_id(77);
  LALA_SYMBOL_CONSTANT SymID GT = SymID::from_id(78);
  ///@}
  /** Logical connector. */
  ///@{
  LALA_SYMBOL_CONSTANT SymID AND = SymID::from_id(79);
  LALA_SYMBOL_CONSTANT SymID OR = SymID::from_id(80);
  LALA_SYMBOL_CONSTANT SymID IMPLY = SymID::from_id(81);
  LALA_SYMBOL_CONSTANT SymID EQUIV = SymID::from_id(82);
  LALA_SYMBOL_CONSTANT SymID NOT = SymID::from_id(83);
  LALA_SYMBOL_CONSTANT SymID XOR = SymID::from_id(84);
  ///@}
  /** If-then-else */
  LALA_SYMBOL_CONSTANT SymID ITE = SymID::from_id(85);
  /** Unary "meta-predicate" indicating that its argument must be maximized, according to the increasing ordering of the underlying universe of discourse. This is not a predicate because it is defined on the solutions space of the whole formulas. */
  LALA_SYMBOL_CONSTANT SymID MAXIMIZE = SymID::from_id(86);
  /** Same as sig::MAXIMIZE, but for minimization. */
  LALA_SYMBOL_CONSTANT SymID MINIMIZE = SymID::from_id(87);
} // namespace sig

#undef LALA_SYMBOL_CONSTANT

static_assert(NUM_BUILTIN_SYMBOLS == sig::MINIMIZE.id() + 1, "The identifiers reserved for the built-in symbols in the `SymbolTable` must match the constants of `sig`.");

/** \return `true` if `op` is a built-in symbol (one of the constants of `sig`), `false` for an extended symbol. */
CUDA constexpr inline bool is_builtin(SymID op) {
  return op.id() >= 0 && op.id() < NUM_BUILTIN_SYMBOLS;
}

/** Pretty-printing of the symbols. Integer symbols and polymorphic comparisons use the usual notation, while real symbols are suffixed by a dot when the integer symbol has the same notation (e.g., `+` and `+.`). */
CUDA NI inline const char* string_of_sig(SymID sig) {
  switch(sig) {
    case sig::ZNEG: return "-";
    case sig::ZABS: return "abs";
    case sig::ZADD: return "+";
    case sig::ZSUB: return "-";
    case sig::ZMUL: return "*";
    case sig::ZPOW: return "^";
    case sig::ZMIN: return "min";
    case sig::ZMAX: return "max";
    case sig::ZTDIV: return "tdiv";
    case sig::ZTMOD: return "tmod";
    case sig::ZFDIV: return "fdiv";
    case sig::ZFMOD: return "fmod";
    case sig::ZCDIV: return "cdiv";
    case sig::ZCMOD: return "cmod";
    case sig::ZEDIV: return "ediv";
    case sig::ZEMOD: return "emod";
    case sig::RNEG: return "-.";
    case sig::RABS: return "abs.";
    case sig::RADD: return "+.";
    case sig::RSUB: return "-.";
    case sig::RMUL: return "*.";
    case sig::RPOW: return "^.";
    case sig::RMIN: return "min.";
    case sig::RMAX: return "max.";
    case sig::RDIV: return "/";
    case sig::RSQRT: return "sqrt";
    case sig::REXP: return "exp";
    case sig::RLN: return "ln";
    case sig::RNROOT: return "nroot";
    case sig::RLOG: return "log";
    case sig::RSIN: return "sin";
    case sig::RCOS: return "cos";
    case sig::RTAN: return "tan";
    case sig::RASIN: return "asin";
    case sig::RACOS: return "acos";
    case sig::RATAN: return "atan";
    case sig::RSINH: return "sinh";
    case sig::RCOSH: return "cosh";
    case sig::RTANH: return "tanh";
    case sig::RASINH: return "asinh";
    case sig::RACOSH: return "acosh";
    case sig::RATANH: return "atanh";
    case sig::FLOOR: return "floor";
    case sig::CEIL: return "ceil";
    case sig::TRUNC: return "trunc";
    case sig::INT2REAL: return "int2real";
    case sig::BOOL2INT: return "bool2int";
    case sig::INT2BOOL: return "int2bool";
    case sig::UNION: return "∪";
    case sig::INTERSECTION: return "∩";
    case sig::DIFFERENCE: return "\\";
    case sig::SYMMETRIC_DIFFERENCE: return "⊖";
    case sig::COMPLEMENT: return "complement";
    case sig::IN: return "∈";
    case sig::SUBSET: return "⊂";
    case sig::SUBSETEQ: return "⊆";
    case sig::SUPSET: return "⊃";
    case sig::SUPSETEQ: return "⊇";
    case sig::CARD: return "card";
    case sig::HULL: return "hull";
    case sig::CONVEX: return "convex";
    case sig::ZEQ: return "=";
    case sig::ZNEQ: return "≠";
    case sig::ZLEQ: return "≤";
    case sig::ZGEQ: return "≥";
    case sig::ZLT: return "<";
    case sig::ZGT: return ">";
    case sig::REQ: return "=.";
    case sig::RNEQ: return "≠.";
    case sig::RLEQ: return "≤.";
    case sig::RGEQ: return "≥.";
    case sig::RLT: return "<.";
    case sig::RGT: return ">.";
    case sig::EQ: return "=";
    case sig::NEQ: return "≠";
    case sig::LEQ: return "≤";
    case sig::GEQ: return "≥";
    case sig::LT: return "<";
    case sig::GT: return ">";
    case sig::AND: return "∧";
    case sig::OR: return "∨";
    case sig::IMPLY: return "⇒";
    case sig::EQUIV: return "⇔";
    case sig::NOT: return "¬";
    case sig::XOR: return "⊕";
    case sig::ITE: return "ite";
    case sig::MAXIMIZE: return "maximize";
    case sig::MINIMIZE: return "minimize";
    default:
      assert(false);
      return "<bug! unknown sig>";
    }
  }

  /** Textual name of the symbols (unambiguous, e.g., `zadd` and `radd`). */
  CUDA NI inline const char* string_of_sig_txt(SymID sig) {
    switch(sig) {
      case sig::ZNEG: return "zneg";
      case sig::ZABS: return "zabs";
      case sig::ZADD: return "zadd";
      case sig::ZSUB: return "zsub";
      case sig::ZMUL: return "zmul";
      case sig::ZPOW: return "zpow";
      case sig::ZMIN: return "zmin";
      case sig::ZMAX: return "zmax";
      case sig::ZTDIV: return "ztdiv";
      case sig::ZTMOD: return "ztmod";
      case sig::ZFDIV: return "zfdiv";
      case sig::ZFMOD: return "zfmod";
      case sig::ZCDIV: return "zcdiv";
      case sig::ZCMOD: return "zcmod";
      case sig::ZEDIV: return "zediv";
      case sig::ZEMOD: return "zemod";
      case sig::RNEG: return "rneg";
      case sig::RABS: return "rabs";
      case sig::RADD: return "radd";
      case sig::RSUB: return "rsub";
      case sig::RMUL: return "rmul";
      case sig::RPOW: return "rpow";
      case sig::RMIN: return "rmin";
      case sig::RMAX: return "rmax";
      case sig::RDIV: return "rdiv";
      case sig::RSQRT: return "rsqrt";
      case sig::REXP: return "rexp";
      case sig::RLN: return "rln";
      case sig::RNROOT: return "rnroot";
      case sig::RLOG: return "rlog";
      case sig::RSIN: return "rsin";
      case sig::RCOS: return "rcos";
      case sig::RTAN: return "rtan";
      case sig::RASIN: return "rasin";
      case sig::RACOS: return "racos";
      case sig::RATAN: return "ratan";
      case sig::RSINH: return "rsinh";
      case sig::RCOSH: return "rcosh";
      case sig::RTANH: return "rtanh";
      case sig::RASINH: return "rasinh";
      case sig::RACOSH: return "racosh";
      case sig::RATANH: return "ratanh";
      case sig::UNION: return "union";
      case sig::INTERSECTION: return "intersection";
      case sig::DIFFERENCE: return "difference";
      case sig::SYMMETRIC_DIFFERENCE: return "symmetric_difference";
      case sig::IN: return "in";
      case sig::SUBSET: return "subset";
      case sig::SUBSETEQ: return "subseteq";
      case sig::SUPSET: return "supset";
      case sig::SUPSETEQ: return "supseteq";
      case sig::ZEQ: return "zeq";
      case sig::ZNEQ: return "zneq";
      case sig::ZLEQ: return "zleq";
      case sig::ZGEQ: return "zgeq";
      case sig::ZLT: return "zlt";
      case sig::ZGT: return "zgt";
      case sig::REQ: return "req";
      case sig::RNEQ: return "rneq";
      case sig::RLEQ: return "rleq";
      case sig::RGEQ: return "rgeq";
      case sig::RLT: return "rlt";
      case sig::RGT: return "rgt";
      case sig::EQ: return "eq";
      case sig::NEQ: return "neq";
      case sig::LEQ: return "leq";
      case sig::GEQ: return "geq";
      case sig::LT: return "lt";
      case sig::GT: return "gt";
      case sig::AND: return "and";
      case sig::OR: return "or";
      case sig::IMPLY: return "imply";
      case sig::EQUIV: return "equiv";
      case sig::NOT: return "not";
      case sig::XOR: return "xor";
      default: return string_of_sig(sig);
    }
  }

  CUDA NI inline constexpr bool is_prefix(SymID sig) {
    return sig == sig::ZABS || sig == sig::RABS || sig == sig::ZMIN || sig == sig::ZMAX || sig == sig::RMIN || sig == sig::RMAX
      || sig == sig::RSQRT || sig == sig::REXP || sig == sig::RLN || sig == sig::RNROOT || sig == sig::RLOG
      || sig == sig::RSIN || sig == sig::RCOS || sig == sig::RTAN || sig == sig::RASIN || sig == sig::RACOS || sig == sig::RATAN
      || sig == sig::RSINH || sig == sig::RCOSH || sig == sig::RTANH || sig == sig::RASINH || sig == sig::RACOSH || sig == sig::RATANH
      || sig == sig::FLOOR || sig == sig::CEIL || sig == sig::TRUNC || sig == sig::INT2REAL || sig == sig::BOOL2INT || sig == sig::INT2BOOL
      || sig == sig::COMPLEMENT || sig == sig::CARD || sig == sig::HULL || sig == sig::CONVEX || sig == sig::ITE || sig == sig::MAXIMIZE || sig == sig::MINIMIZE;
  }

  /** Integer arithmetic function symbols (`sig::ZNEG`...`sig::ZEMOD`). */
  CUDA NI inline constexpr bool is_z_arith(SymID sig) {
    return sig >= sig::ZNEG && sig <= sig::ZEMOD;
  }

  /** Real arithmetic function symbols (`sig::RNEG`...`sig::RATANH`). */
  CUDA NI inline constexpr bool is_r_arith(SymID sig) {
    return sig >= sig::RNEG && sig <= sig::RATANH;
  }

  /** Conversion symbols between Booleans, integers and real numbers. */
  CUDA NI inline constexpr bool is_conversion(SymID sig) {
    return sig == sig::FLOOR || sig == sig::CEIL || sig == sig::TRUNC || sig == sig::INT2REAL || sig == sig::BOOL2INT || sig == sig::INT2BOOL;
  }

  CUDA NI inline constexpr bool is_z_division(SymID sig) {
    return sig == sig::ZTDIV || sig == sig::ZEDIV || sig == sig::ZFDIV || sig == sig::ZCDIV;
  }

  CUDA NI inline constexpr bool is_z_modulus(SymID sig) {
    return sig == sig::ZTMOD || sig == sig::ZEMOD || sig == sig::ZFMOD || sig == sig::ZCMOD;
  }

  CUDA NI inline constexpr SymID corresponding_z_division(SymID sig) {
    switch(sig) {
      case sig::ZTMOD: return sig::ZTDIV;
      case sig::ZEMOD: return sig::ZEDIV;
      case sig::ZFMOD: return sig::ZFDIV;
      case sig::ZCMOD: return sig::ZCDIV;
      default:
        assert(false);
        return sig; // To silence compiler warning.
    }
  }

  CUDA NI inline constexpr bool is_division(SymID sig) {
    return sig == sig::RDIV || is_z_division(sig);
  }

  CUDA NI inline constexpr bool is_modulo(SymID sig) {
    return is_z_modulus(sig);
  }

  CUDA NI inline constexpr bool is_associative(SymID sig) {
    return sig == sig::ZADD || sig == sig::ZMUL || sig == sig::RADD || sig == sig::RMUL
      || sig == sig::ZMIN || sig == sig::ZMAX || sig == sig::RMIN || sig == sig::RMAX
      || sig == sig::AND || sig == sig::OR || sig == sig::EQUIV || sig == sig::XOR
      || sig == sig::UNION || sig == sig::INTERSECTION;
  }

  CUDA NI inline constexpr bool is_commutative(SymID sig) {
    // All operators defined in `is_associative` are also commutative for now.
    return is_associative(sig) || sig == sig::ZEQ || sig == sig::REQ || sig == sig::EQ;
  }

  CUDA NI inline constexpr bool is_z_comparison(SymID sig) {
    return sig >= sig::ZEQ && sig <= sig::ZGT;
  }

  CUDA NI inline constexpr bool is_r_comparison(SymID sig) {
    return sig >= sig::REQ && sig <= sig::RGT;
  }

  /** Polymorphic comparisons (`sig::EQ`, `sig::NEQ`, `sig::LEQ`, `sig::GEQ`, `sig::LT`, `sig::GT`). */
  CUDA NI inline constexpr bool is_polymorphic_comparison(SymID sig) {
    return sig >= sig::EQ && sig <= sig::GT;
  }

  /** Monomorphic comparisons over integers or real numbers. */
  CUDA NI inline constexpr bool is_arithmetic_comparison(SymID sig) {
    return is_z_comparison(sig) || is_r_comparison(sig);
  }

  CUDA NI inline constexpr bool is_logical(SymID sig) {
    return sig == sig::AND || sig == sig::OR || sig == sig::IMPLY || sig == sig::EQUIV || sig == sig::NOT || sig == sig::XOR;
  }

  CUDA NI inline constexpr bool is_predicate(SymID sig) {
    return sig == sig::IN || sig == sig::SUBSET || sig == sig::SUBSETEQ || sig == sig::SUPSET || sig == sig::SUPSETEQ
      || is_arithmetic_comparison(sig) || is_polymorphic_comparison(sig);
  }

  /** \return The sort of the result of the symbol `sig`, or `{}` if it depends on the sorts of its arguments (set functions and `sig::ITE`). */
  template <class Allocator>
  CUDA NI std::optional<Sort<Allocator>> result_sort_of(SymID sig) {
    using sort_t = Sort<Allocator>;
    if(is_z_arith(sig) || sig == sig::FLOOR || sig == sig::CEIL || sig == sig::TRUNC || sig == sig::BOOL2INT || sig == sig::CARD) {
      return sort_t(sort_t::Int);
    }
    if(is_r_arith(sig) || sig == sig::INT2REAL) {
      return sort_t(sort_t::Real);
    }
    if(is_predicate(sig) || is_logical(sig) || sig == sig::CONVEX || sig == sig::INT2BOOL || sig == sig::MAXIMIZE || sig == sig::MINIMIZE) {
      return sort_t(sort_t::Bool);
    }
    return {};
  }
}

namespace battery {
  /** A built-in symbol is printed with its notation (e.g., `+`), any other symbol with its name. */
  template<>
  CUDA NI inline void print(const lala::SymID& s) {
    if(lala::is_builtin(s)) {
      printf("%s", lala::string_of_sig(s));
    }
    else {
      s.print();
    }
  }
}

/* ------------------------------------------------------------------------------------------- *
 * 3. Terms and formulas: `Term` and `FormulaArena`
 * ------------------------------------------------------------------------------------------- */

/** A compact representation of formulas.
 *
 * A term (variable, constant, application, set, existential, ...) is a `Term`, 32 bits, read through its arena (`arena.child(t, i)`, `arena.op(t)`, ...).
 * Variables, Booleans and small integers are immediate: their value is stored in the `Term` itself.
 * The other terms are stored in a block of the arena: a header followed by their payload (e.g., the children of an application, which are `Term`s).
 * Such a `Term` holds the offset of its block in the buffer of the arena; blocks start on an 8-byte boundary.
 * Every `Term` also holds its kind (`TermKind`), so the kind is known without reading the arena.
 *
 * Differently from first-order logic, the existential quantifier does not have a subformula, i.e., we write \f$ \exists{x:Int} \land \exists{y:Int} \land x < y\f$.
 * This semantics comes from "dynamic predicate logic" where a formula is interpreted in a context (here the abstract element).
 *
 * Holding the same `Term` of a block in several places is free, and the block is shared.
 * Consequently, an in-place edit (`children_mut`, `set_op`) is visible through every `Term` of that block: only edit blocks you created and did not share.
 * `==` on terms is identity (the same bits); the structural equality is `arena.equal(a, b)`. */

namespace lala {

/** The kind of a term, stored in the 3 low bits of every `Term` (`Term::kind`), and in the header of every block.
 * The immediate kinds (`BOOL`, `INT`, `VAR`) are stored in the `Term` itself; the other kinds are stored in a block of a `FormulaArena`. */
enum class TermKind : uint8_t {
  BOOL = 0,     ///< A Boolean, immediate.
  INT = 1,      ///< An integer in `[Term::MIN_INT, Term::MAX_INT]`, immediate.
  VAR = 2,      ///< A variable, immediate: the payload is the identifier of its symbol.
  BIG_INT = 3,  ///< An integer outside `[Term::MIN_INT, Term::MAX_INT]`. Block payload: an int64 (2 words).
  REAL = 4,     ///< A real number approximated by the interval `[lb, ub]`. Block payload: 2 doubles (4 words).
  SET = 5,      ///< `{l1..u1, ..., ln..un}`. Block payload: `Term[2n]`, the bounds of the intervals.
  EXISTS = 6,   ///< `var x:sort`. No block payload: `x` and the sort are in the header.
  APP = 7       ///< `op(c1, ..., cn)`, `op` is a built-in (`sig::`) or an extended symbol. Block payload: `Term[n]`.
};

/** A term, 32 bits: its kind (`TermKind`, 3 low bits) and a 29-bit payload.
 * Immediate terms are stored in the `Term` itself: Booleans (`BOOL`), integers in `[MIN_INT, MAX_INT]` (`INT`) and variables (`VAR`, the payload is the identifier of the symbol).
 * Every other term is stored in a block of a `FormulaArena`, and the payload is the offset of the block in the buffer of the arena, in 8-byte units (blocks start on an 8-byte boundary).
 * Hence the kind of a term is known without reading the arena. */
class Term {
  uint32_t bits;
  CUDA constexpr explicit Term(uint32_t bits): bits(bits) {}
  CUDA constexpr Term(TermKind kind, uint32_t payload): bits((payload << 3) | static_cast<uint32_t>(kind)) {}

public:
  static constexpr int32_t MIN_INT = -(1 << 28);
  static constexpr int32_t MAX_INT = (1 << 28) - 1;
  static constexpr uint32_t MAX_PAYLOAD = (1u << 29) - 1;
  /** The maximal offset of a block, in 32-bit words (the arena holds at most 4 GiB). */
  static constexpr size_t MAX_OFFSET = 2 * static_cast<size_t>(MAX_PAYLOAD);

  /** The default term is `true`. */
  CUDA constexpr Term(): Term(TermKind::BOOL, 1) {}

  CUDA static constexpr Term from_bits(uint32_t b) { return Term(b); }

  /** A block of kind `kind` at the (even) offset `offset`, in 32-bit words. */
  CUDA static constexpr Term block(TermKind kind, size_t offset) {
    assert(kind >= TermKind::BIG_INT && offset % 2 == 0 && offset <= MAX_OFFSET);
    return Term(kind, static_cast<uint32_t>(offset / 2));
  }

  CUDA static constexpr Term var(SymID x) {
    assert(x.is_valid() && static_cast<uint32_t>(x.id()) <= MAX_PAYLOAD);
    return Term(TermKind::VAR, static_cast<uint32_t>(x.id()));
  }

  CUDA static constexpr Term boolean(bool b) {
    return Term(TermKind::BOOL, static_cast<uint32_t>(b));
  }

  CUDA static constexpr bool fits_inline(logic_int v) {
    return v >= MIN_INT && v <= MAX_INT;
  }

  /** \pre `fits_inline(v)`; use `FormulaArena::make_int` for any integer. */
  CUDA static constexpr Term small_int(logic_int v) {
    assert(fits_inline(v));
    return Term((static_cast<uint32_t>(static_cast<int32_t>(v)) << 3) | static_cast<uint32_t>(TermKind::INT));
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

  CUDA constexpr bool operator==(const Term& other) const { return bits == other.bits; }
  CUDA constexpr bool operator!=(const Term& other) const { return bits != other.bits; }
};

static_assert(sizeof(Term) == 4);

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
  battery::span<const Term> bounds;
public:
  CUDA explicit SetIntervals(battery::span<const Term> bounds): bounds(bounds) {}
  CUDA size_t size() const { return bounds.size() / 2; }
  CUDA bool empty() const { return bounds.empty(); }
  CUDA battery::tuple<Term, Term> operator[](size_t i) const { return battery::make_tuple(bounds[2 * i], bounds[2 * i + 1]); }
};

/** The blocks of a formula, in a single buffer, and the roots of the formula: the formula is the conjunction of its roots (`true` if there is none).
 * Every 32-bit word of the buffer is a `Term`; the header and the payload of a block are stored as raw bits (`Term::from_bits`).
 * Hence the children of an application are a real array of `Term`, and `children()` is a span over the buffer, on the host and on the device.
 * A `Term` remains valid when the buffer grows, but a span returned by `children()` does not survive a `make*` that reallocates the buffer.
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

  /** Throw `std::length_error` if a block cannot start at `offset` (in 32-bit words): a `Term` addresses at most `Term::MAX_OFFSET` words, i.e., 4 GiB.
   * This check is not an assertion: in a release build, an offset beyond the limit would silently wrap around and the term would point to another block.
   * It is public for testing. */
  static void check_offset(size_t offset) {
    if(offset > Term::MAX_OFFSET) {
      throw std::length_error("FormulaArena: the formula needs more than 2^30 words of 32 bits (4 GiB), the maximal size a term can address.");
    }
  }

private:
  battery::vector<Term, allocator_type> words;
  battery::vector<Term, allocator_type> roots_;

  CUDA uint32_t word(size_t i) const { return words[i].raw(); }

  /** Ensure that `extra` more elements can be pushed in `v` without reallocation; grows by 1.5x to bound the unused capacity. */
  static void ensure_capacity(battery::vector<Term, allocator_type>& v, size_t extra) {
    size_t needed = v.size() + extra;
    if(needed > v.capacity()) {
      size_t grown = v.capacity() + v.capacity() / 2;
      v.reserve(grown > needed ? grown : needed);
    }
  }

  void push_word(uint32_t w) {
    words.push_back(Term::from_bits(w));
  }

  /** The first word of a block that `compact()` has moved. `BOOL` is never the kind of a block. */
  static constexpr uint32_t FORWARDED = static_cast<uint32_t>(TermKind::BOOL);

  /** Push the header of a block and return the term stored in the block; the capacity must have been ensured before.
   * Every block has an even size, so the buffer always has an even size and every block starts on an 8-byte boundary. */
  Term push_header(TermKind kind, uint32_t n, int sym) {
    assert(fits_n(n));
    assert(words.size() % 2 == 0);
    check_offset(words.size());
    Term res = Term::block(kind, words.size());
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

  CUDA static constexpr Term make_true() { return Term::boolean(true); }
  CUDA static constexpr Term make_false() { return Term::boolean(false); }
  CUDA static constexpr Term make_bool(bool b) { return Term::boolean(b); }
  CUDA static constexpr Term make_var(SymID x) { return Term::var(x); }

  /** `op(children...)`. If `flatten` and `op` is a built-in associative symbol, the children `op(...)` are merged into the new application. */
  Term make(SymID op, battery::span<const Term> children, bool flatten = true) {
    assert(op.is_valid());
    bool merge = flatten && ::lala::is_builtin(op) && is_associative(op);
    size_t n = children.size();
    if(merge) {
      n = 0;
      for(Term c : children) {
        n += is_app_of(c, op) ? arity(c) : 1;
      }
    }
    // `children` might be a span over `words` (e.g. the children of another application): we compute its position before the buffer is reallocated.
    const Term* base = words.data();
    bool aliased = words.size() > 0 && children.data() >= base && children.data() < base + words.size();
    size_t alias_offset = aliased ? static_cast<size_t>(children.data() - base) : 0;
    ensure_capacity(words, size_of(TermKind::APP, static_cast<uint32_t>(n)));
    const Term* src = aliased ? words.data() + alias_offset : children.data();
    Term res = push_header(TermKind::APP, static_cast<uint32_t>(n), op.id());
    for(size_t i = 0; i < children.size(); ++i) {
      Term c = src[i];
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

  Term make(SymID op, std::initializer_list<Term> children, bool flatten = true) {
    return make(op, battery::span<const Term>(children.begin(), children.size()), flatten);
  }

  /** A set of intervals, given by their bounds: `bounds = {l1, u1, l2, u2, ...}`. */
  Term make_set(battery::span<const Term> bounds) {
    assert(bounds.size() % 2 == 0);
    const Term* base = words.data();
    bool aliased = words.size() > 0 && bounds.data() >= base && bounds.data() < base + words.size();
    size_t alias_offset = aliased ? static_cast<size_t>(bounds.data() - base) : 0;
    ensure_capacity(words, 2 + bounds.size());
    const Term* src = aliased ? words.data() + alias_offset : bounds.data();
    Term res = push_header(TermKind::SET, static_cast<uint32_t>(bounds.size() / 2), 0);
    for(size_t i = 0; i < bounds.size(); ++i) {
      words.push_back(src[i]);
    }
    return res;
  }

  Term make_set(std::initializer_list<Term> bounds) {
    return make_set(battery::span<const Term>(bounds.begin(), bounds.size()));
  }

  template <class Alloc2>
  Term make_exists(SymID x, const Sort<Alloc2>& sort) {
    assert(x.is_valid());
    ensure_capacity(words, 2);
    return push_header(TermKind::EXISTS, encode_sort(sort_type(sort, get_allocator())), x.id());
  }

  /** Any integer: immediate if it fits in a `Term`, otherwise in a block. */
  Term make_int(logic_int v) {
    if(Term::fits_inline(v)) {
      return Term::small_int(v);
    }
    ensure_capacity(words, 4);
    Term res = push_header(TermKind::BIG_INT, 0, 0);
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    push_word(static_cast<uint32_t>(bits));
    push_word(static_cast<uint32_t>(bits >> 32));
    return res;
  }

  Term make_real(double lb, double ub) {
    ensure_capacity(words, 6);
    Term res = push_header(TermKind::REAL, 0, 0);
    for(double d : {lb, ub}) {
      uint64_t bits;
      std::memcpy(&bits, &d, sizeof(bits));
      push_word(static_cast<uint32_t>(bits));
      push_word(static_cast<uint32_t>(bits >> 32));
    }
    return res;
  }

  /** A deep copy of `term`, a term of `other` (possibly this arena), into this arena. Shared blocks are copied as many times as they occur. */
  template <class Alloc2>
  Term copy_from(const FormulaArena<Alloc2>& other, Term term) {
    if(!term.is_block()) {
      return term;
    }
    switch(term.kind()) {
      case TermKind::BIG_INT: return make_int(other.int_value(term));
      case TermKind::REAL: return make_real(battery::get<0>(other.real(term)), battery::get<1>(other.real(term)));
      case TermKind::EXISTS: return make_exists(other.exists_var(term), other.exists_sort(term));
      case TermKind::SET:
      case TermKind::APP: {
        // The children are read by index: `other` might be this arena, whose buffer can be reallocated by the copies.
        size_t k = other.children(term).size();
        battery::vector<Term, allocator_type> copied(get_allocator());
        copied.reserve(k);
        for(size_t i = 0; i < k; ++i) {
          copied.push_back(copy_from(other, other.child(term, i)));
        }
        battery::span<const Term> cs(copied.data(), copied.size());
        return term.kind() == TermKind::SET ? make_set(cs) : make(other.op(term), cs, false);
      }
      default: assert(false); return term;
    }
  }

  /* --- Roots --- */

  /** Add `term` to the conjunction of the roots. If `flatten` and `term` is a conjunction, it is split into several roots. */
  void push_root(Term term, bool flatten = true) {
    if(flatten && is_app_of(term, sig::AND)) {
      size_t first = term.offset() + 2;
      size_t k = arity(term);
      for(size_t i = 0; i < k; ++i) {
        push_root(words[first + i], true);
      }
    }
    else {
      ensure_capacity(roots_, 1);
      roots_.push_back(term);
    }
  }

  CUDA battery::span<const Term> roots() const { return battery::span<const Term>(roots_.data(), roots_.size()); }
  CUDA battery::span<Term> roots_mut() { return battery::span<Term>(roots_.data(), roots_.size()); }

  /** Replace the roots by `new_roots` (they are not flattened). */
  void set_roots(battery::span<const Term> new_roots) {
    battery::vector<Term, allocator_type> rs(get_allocator());
    rs.reserve(new_roots.size());
    for(Term root : new_roots) { rs.push_back(root); }
    roots_ = std::move(rs);
  }

  void clear_roots() { roots_ = battery::vector<Term, allocator_type>(get_allocator()); }

  /* --- Reading (host and device) --- */

  CUDA BlockHeader header(Term term) const {
    uint32_t w0 = word(term.offset());
    return BlockHeader{static_cast<TermKind>(w0 & 7u), w0 >> 3, SymID::from_id(static_cast<int>(word(term.offset() + 1)))};
  }

  CUDA bool is_app(Term term) const { return term.kind() == TermKind::APP; }
  CUDA bool is_app_of(Term term, SymID op) const { return is_app(term) && this->op(term) == op; }
  CUDA bool is_set(Term term) const { return term.kind() == TermKind::SET; }
  CUDA bool is_exists(Term term) const { return term.kind() == TermKind::EXISTS; }
  CUDA bool is_real(Term term) const { return term.kind() == TermKind::REAL; }
  /** Integers, immediate or in a block. */
  CUDA bool is_int(Term term) const { return term.kind() == TermKind::INT || term.kind() == TermKind::BIG_INT; }

  /** APP: the number of children. SET: the number of intervals. */
  CUDA uint32_t arity(Term term) const { return word(term.offset()) >> 3; }

  /** APP: the operator. */
  CUDA SymID op(Term term) const { assert(is_app(term)); return SymID::from_id(static_cast<int>(word(term.offset() + 1))); }

  /** APP: its `n` children. SET: the `2n` bounds of its intervals. */
  CUDA battery::span<const Term> children(Term term) const {
    BlockHeader h = header(term);
    assert(h.kind == TermKind::APP || h.kind == TermKind::SET);
    size_t k = h.kind == TermKind::SET ? 2 * static_cast<size_t>(h.n) : h.n;
    return battery::span<const Term>(words.data() + term.offset() + 2, k);
  }

  /** The `i`-th child of `term` if it is an application, or its `i`-th bound if it is a set. */
  CUDA Term child(Term term, size_t i) const { return children(term)[i]; }

  /** A descendant of `term`: `child(term, i, j, ...)` is `child(child(term, i), j, ...)`, e.g., `child(term, 1, 0)` is the first child of the second child of `term`. */
  template <class... Is>
    requires (std::is_integral_v<Is> && ...)
  CUDA Term child(Term term, size_t i, size_t j, Is... is) const {
    return child(child(term, i), j, is...);
  }

  /** SET: its intervals. */
  CUDA SetIntervals set_intervals(Term term) const { assert(is_set(term)); return SetIntervals(children(term)); }

  /** APP: `true` if the operator is a built-in symbol (`sig::`), whose meaning is known. */
  CUDA bool is_builtin(Term term) const { return is_app(term) && ::lala::is_builtin(op(term)); }
  /** An application of a built-in symbol to one argument: its callers dispatch on the meaning of the symbol. */
  CUDA bool is_unary(Term term) const { return is_builtin(term) && arity(term) == 1; }
  /** An application of a built-in symbol to two arguments: its callers dispatch on the meaning of the symbol. */
  CUDA bool is_binary(Term term) const { return is_builtin(term) && arity(term) == 2; }

  /** A Boolean, an integer, a real number or a set. */
  CUDA bool is_constant(Term term) const { return term.is_bool() || is_int(term) || is_real(term) || is_set(term); }
  /** `true`, or an integer different from 0. */
  CUDA bool is_true(Term term) const { return (term.is_bool() && term.boolean()) || (is_int(term) && int_value(term) != 0); }
  /** `false`, or the integer 0. */
  CUDA bool is_false(Term term) const { return (term.is_bool() && !term.boolean()) || (is_int(term) && int_value(term) == 0); }
  /** \pre A Boolean (`false` is 0, `true` is 1) or an integer. */
  CUDA logic_int to_z(Term term) const {
    assert(term.is_bool() || is_int(term));
    return term.is_bool() ? (term.boolean() ? 1 : 0) : int_value(term);
  }

  CUDA SymID exists_var(Term term) const { assert(is_exists(term)); return header(term).sym; }
  CUDA uint32_t exists_sort_code(Term term) const { assert(is_exists(term)); return arity(term); }
  sort_type exists_sort(Term term) const { return decode_sort(exists_sort_code(term), get_allocator()); }
  Existential exists(Term term) const { return battery::make_tuple(exists_var(term), exists_sort(term)); }

  /** The sort of `term` when it can be determined without an environment: never for a variable or an extended symbol. */
  std::optional<sort_type> sort(Term term) const {
    switch(term.kind()) {
      case TermKind::BOOL: return sort_type(sort_type::Bool);
      case TermKind::INT:
      case TermKind::BIG_INT: return sort_type(sort_type::Int);
      case TermKind::REAL: return sort_type(sort_type::Real);
      case TermKind::VAR: return {};
      case TermKind::EXISTS: return exists_sort(term);
      case TermKind::SET: {
        for(Term bound : children(term)) {
          auto subsort = sort(bound);
          if(subsort.has_value()) {
            return sort_type(sort_type::Set, std::move(*subsort), get_allocator());
          }
        }
        return {};
      }
      case TermKind::APP: {
        SymID sym = op(term);
        if(!::lala::is_builtin(sym)) {
          return {};
        }
        auto res = result_sort_of<Allocator>(sym);
        if(res.has_value()) {
          return res;
        }
        for(size_t i = (sym == sig::ITE ? 1 : 0); i < arity(term); ++i) {
          auto subsort = sort(child(term, i));
          if(subsort.has_value()) {
            return subsort;
          }
        }
        return {};
      }
    }
    return {};
  }

  CUDA logic_int int_value(Term term) const {
    assert(is_int(term));
    if(term.is_small_int()) {
      return term.small_int_value();
    }
    uint64_t bits = static_cast<uint64_t>(word(term.offset() + 2)) | (static_cast<uint64_t>(word(term.offset() + 3)) << 32);
    logic_int v;
    memcpy(&v, &bits, sizeof(v));
    return v;
  }

  CUDA logic_real real(Term term) const {
    assert(is_real(term));
    double d[2];
    for(int i = 0; i < 2; ++i) {
      uint64_t bits = static_cast<uint64_t>(word(term.offset() + 2 + 2*i)) | (static_cast<uint64_t>(word(term.offset() + 3 + 2*i)) << 32);
      memcpy(&d[i], &bits, sizeof(double));
    }
    return battery::make_tuple(d[0], d[1]);
  }

  /** The number of bytes of the blocks (the roots are not included). */
  CUDA size_t bytes() const { return words.size() * sizeof(Term); }
  CUDA size_t capacity_bytes() const { return words.capacity() * sizeof(Term); }
  CUDA size_t roots_bytes() const { return roots_.size() * sizeof(Term); }

  /* --- In-place edits (pre: the block is not shared) --- */

  /** Overwrite the children of an application (or the bounds of a set); a child can be replaced by any `Term`. */
  CUDA battery::span<Term> children_mut(Term term) {
    BlockHeader h = header(term);
    assert(h.kind == TermKind::APP || h.kind == TermKind::SET);
    size_t k = h.kind == TermKind::SET ? 2 * static_cast<size_t>(h.n) : h.n;
    return battery::span<Term>(words.data() + term.offset() + 2, k);
  }

  CUDA void set_op(Term term, SymID op) {
    assert(is_app(term) && op.is_valid());
    words[term.offset() + 1] = Term::from_bits(static_cast<uint32_t>(op.id()));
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
   * A block shared by several parents stays shared. Every `Term` held outside the roots is invalidated.
   * The reachable blocks are copied into a new buffer (Cheney's algorithm), each copied block leaving a forwarding marker in the old buffer. */
  void compact() {
    battery::vector<Term, allocator_type> to(get_allocator());
    auto forward = [&](Term term) -> Term {
      if(!term.is_block()) {
        return term;
      }
      size_t o = term.offset();
      uint32_t w0 = words[o].raw();
      if((w0 & 7u) == FORWARDED) {
        return words[o + 1];
      }
      size_t size = size_of(static_cast<TermKind>(w0 & 7u), w0 >> 3);
      ensure_capacity(to, size);
      Term moved = Term::block(term.kind(), to.size());
      for(size_t i = 0; i < size; ++i) {
        to.push_back(words[o + i]);
      }
      words[o] = Term::from_bits(FORWARDED);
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
          Term term = forward(to[scan + 2 + j]);
          to[scan + 2 + j] = term;
        }
      }
      scan += size_of(k, n);
    }
    words = std::move(to);
  }

  /* --- Comparison and printing --- */

  /** Structural equality of `a` in this arena and `b` in `other`. */
  template <class Alloc2>
  bool equal(Term a, const FormulaArena<Alloc2>& other, Term b) const {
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

  bool equal(Term a, Term b) const { return equal(a, *this, b); }

  /** Print `term` (prefixed by `% ` if `top_level`, as a comment in the output of a solver). */
  void print(Term term, bool top_level = false) const {
    if(top_level) {
      printf("%% ");
    }
    switch(term.kind()) {
      case TermKind::BOOL: printf("%s", term.boolean() ? "true" : "false"); break;
      case TermKind::INT: printf("%lld", term.small_int_value()); break;
      case TermKind::VAR: term.var().print(); break;
      case TermKind::BIG_INT: printf("%lld", int_value(term)); break;
      case TermKind::REAL: {
        auto [lb, ub] = real(term);
        if(lb == ub) { battery::print(lb); }
        else {
          printf("[");
          battery::print(lb);
          printf("..");
          battery::print(ub);
          printf("]");
        }
        break;
      }
      case TermKind::SET: {
        auto bounds = children(term);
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
        exists_var(term).print();
        printf(":");
        exists_sort(term).print();
        break;
      }
      case TermKind::APP: print_app(term, top_level); break;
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

  void print_app(Term term, bool top_level) const {
    SymID op = this->op(term);
    auto cs = children(term);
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

} // namespace lala

#endif // LALA_CORE_AST_HPP
