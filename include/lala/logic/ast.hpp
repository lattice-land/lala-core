// Copyright 2021 Pierre Talbot

#ifndef LALA_CORE_AST_HPP
#define LALA_CORE_AST_HPP

#include "battery/utility.hpp"
#include "battery/vector.hpp"
#include "battery/string.hpp"
#include "battery/tuple.hpp"
#include "battery/variant.hpp"
#include "battery/shared_ptr.hpp"
#include "battery/unique_ptr.hpp"
#include "sort.hpp"
#include "symbol.hpp"
#include <optional>

#ifdef _WINDOWS
# undef DIFFERENCE // Avoid clash with #define in WinUser.h
# undef IN         // Avoid clash with #define in ntdef.h
#endif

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
  template<>
  CUDA NI inline void print(const lala::SymID& sig) {
    printf("%s", lala::string_of_sig(sig));
  }
}

#endif
