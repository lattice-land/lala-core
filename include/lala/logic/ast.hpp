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
  We represent \f$ X \f$ by symbols (see `SymID`), while \f$ F \f$ and \f$ P \f$ are described in the following enumeration `Sig`.
  For programming conveniency, we suppose that logical connectors are included in the set of predicates and thus are in the signature as well.
  Finally, function symbols and predicates are at the "same level".
  Hence a predicate can occur as the argument of a function (after conversion with `BOOL2INT`), which is convenient when modelling, consider for example a cardinality constraint: \f$ (\mathit{bool2int}(x > 4) + \mathit{bool2int}(y < 4) + \mathit{bool2int}(z = 3)) \neq 2 \f$.

  The signature is sorted (see `Sort`), and there are two kinds of symbols:
    * Monomorphic symbols, whose sorts are fixed by their names. Arithmetic symbols are prefixed by their carrier: `Z` for integers (e.g., `ZADD`) and `R` for real numbers (e.g., `RADD`).
    * Polymorphic symbols, which are not prefixed: the comparisons `EQ`, `NEQ`, `LEQ`, `GEQ`, `LT`, `GT`, the set symbols and `ITE`.
      Polymorphic comparisons are used over sets (lexicographic ordering) but could eventually be used for any sort.
  There is no implicit coercion between sorts: we use the conversion symbols `FLOOR`, `CEIL`, `TRUNC`, `INT2REAL`, `BOOL2INT` and `INT2BOOL`.

  Division and modulus are defined as usual over continuous domains such as rational and real numbers.
  However, it gets more tricky when defined over discrete domains such as integers and floating-point numbers, since there is not a single definition of division and modulus.
  The various kinds of discrete divisions are explained in (Leijend D. (2003). Division and Modulus for Computer Scientists), and we add four of those definitions to the logical signature.
  There are several use-cases of modulus and division:
    * If you write a constraint model, you probably want to use euclidean division and modulus (ZEDIV, ZEMOD) as this is the most "mathematical" definition.
    * If you intend to model the semantics of a programming language, you should use the same kind of division as the one present in your programming language (most likely truncated division).

  A `Sig` is the identifier of any function or predicate symbol in the `SymbolTable` (see `NUM_BUILTIN_SYMBOLS`).
  The enumerators are the built-in symbols, whose meaning is known.
  Any other value is an extended symbol (e.g., the search annotation `search`), whose meaning is left to the abstract domains: it is equal to no enumerator, and the predicates below (`is_logical`, `is_predicate`, ...) are false on it.
  The underlying type is fixed, so that every identifier is a valid value of `Sig`.
 */
enum Sig : int {
  ///@{
  ZNEG, ZABS, ///< Unary integer arithmetic function symbols.
  ZADD, ZSUB, ZMUL, ZPOW, ZMIN, ZMAX, ///< Binary integer arithmetic function symbols. The exponent of `ZPOW` must be positive.
  ZTDIV, ZTMOD, ///< Truncated division, present in most programming languages, is defined as \f$ a\,\mathbf{tdiv}\,b = \mathit{trunc}(a/b) \f$, i.e., it rounds towards zero. Modulus is defined as \f$ a\,\mathbf{tmod}\,b = a - b * (a\,\mathbf{tdiv}\,b) \f$.
  ZFDIV, ZFMOD, ///< Floor division (Knuth D. (1972). The Art of Computer Programming, Vol 1, Fundamental Algorithms), is defined as \f$ a\,\mathbf{fdiv}\,b = \lfloor a/b \rfloor \f$, i.e., it rounds towards negative infinity. Modulus is defined as \f$ a\,\mathbf{fmod}\,b = a - b * (a\,\mathbf{fdiv}\,b) \f$.
  ZCDIV, ZCMOD, ///< Ceil division is defined as \f$ a\,\mathbf{cdiv}\,b = \lceil a/b \rceil \f$. Modulus is defined as \f$ a\,\mathbf{cmod}\,b = a - b * (a\,\mathbf{cdiv}\,b) \f$.
  ZEDIV, ZEMOD, ///< Euclidean division (Boute T. R. (1992). The Euclidean definition of the functions div and mod). The properties satisfy by this division are: (1) \f$ a\,\mathbf{ediv}\,b \in \mathbb{Z} \f$, (2) \f$ a = b * (a\,\mathbf{ediv}\,b) + (a\,\mathbf{emod}\,b) \f$ and (3) \f$ 0 \leq a\,\mathbf{emod}\,b < |b|\f$. Further, note that Euclidean division satisfies \f$ a\,\mathbf{ediv}\,(-b) = -(a\,\mathbf{ediv}\,b) \f$ and \f$ a\,\mathbf{emod}\,(-b) = a\,\mathbf{emod}\,b \f$.
  RNEG, RABS, ///< Unary real arithmetic function symbols.
  RADD, RSUB, RMUL, RPOW, RMIN, RMAX, ///< Binary real arithmetic function symbols.
  RDIV, ///< Division over real numbers.
  RSQRT, REXP, RLN, ///< Square root, natural exponential and natural logarithm function symbols.
  RNROOT, RLOG, ///< nth root (the index is an integer) and logarithm to base (both binary function symbols).
  RSIN, RCOS, RTAN, RASIN, RACOS, RATAN, RSINH, RCOSH, RTANH, RASINH, RACOSH, RATANH, ///< Trigonometric unary function symbols.
  FLOOR, CEIL, TRUNC, ///< Conversions from real to integer.
  INT2REAL, ///< Conversion from integer to real.
  BOOL2INT, ///< Conversion from Boolean to integer (false is 0 and true is 1).
  INT2BOOL, ///< Conversion from integer to Boolean (0 is false, and any other integer is true).
  UNION, INTERSECTION, DIFFERENCE, SYMMETRIC_DIFFERENCE, COMPLEMENT, ///< Set functions.
  SUBSET, SUBSETEQ, SUPSET, SUPSETEQ, ///< Set inclusion predicates.
  IN, ///< Set membership predicate.
  CARD, ///< Cardinality function from set to integer.
  HULL, ///< Unary function performing the convex hull of a set, e.g., \f$ \mathit{hull}(s) = \{x \;|\; \mathit{min}(s) \leq x \leq \mathit{max}(s) \} \f$.
  CONVEX, ///< Unary predicate, requiring \f$ s = \mathit{hull}(s) \f$.
  ZEQ, ZNEQ, ZLEQ, ZGEQ, ZLT, ZGT, ///< Integer comparison predicates.
  REQ, RNEQ, RLEQ, RGEQ, RLT, RGT, ///< Real comparison predicates.
  EQ, NEQ, LEQ, GEQ, LT, GT, ///< Polymorphic comparison predicates. When applied to sets, the ordering is the lexicographic ordering of the sorted sets according to the underlying natural ordering of the elements.
  AND, OR, IMPLY, EQUIV, NOT, XOR, ///< Logical connector.
  ITE, ///< If-then-else
  MAXIMIZE, ///< Unary "meta-predicate" indicating that its argument must be maximized, according to the increasing ordering of the underlying universe of discourse. This is not a predicate because it is defined on the solutions space of the whole formulas.
  MINIMIZE ///< Same as MAXIMIZE, but for minimization.
  ///@}
};

static_assert(NUM_BUILTIN_SYMBOLS == MINIMIZE + 1, "The identifiers reserved for the built-in symbols in the `SymbolTable` must match `Sig`.");

/** \return `true` if `sig` is a built-in symbol (one of the enumerators of `Sig`), `false` for an extended symbol. */
CUDA constexpr inline bool is_builtin(Sig sig) {
  return sig >= 0 && sig < NUM_BUILTIN_SYMBOLS;
}

/** Pretty-printing of the symbols. Integer symbols and polymorphic comparisons use the usual notation, while real symbols are suffixed by a dot when the integer symbol has the same notation (e.g., `+` and `+.`). */
CUDA NI inline const char* string_of_sig(Sig sig) {
  switch(sig) {
    case ZNEG: return "-";
    case ZABS: return "abs";
    case ZADD: return "+";
    case ZSUB: return "-";
    case ZMUL: return "*";
    case ZPOW: return "^";
    case ZMIN: return "min";
    case ZMAX: return "max";
    case ZTDIV: return "tdiv";
    case ZTMOD: return "tmod";
    case ZFDIV: return "fdiv";
    case ZFMOD: return "fmod";
    case ZCDIV: return "cdiv";
    case ZCMOD: return "cmod";
    case ZEDIV: return "ediv";
    case ZEMOD: return "emod";
    case RNEG: return "-.";
    case RABS: return "abs.";
    case RADD: return "+.";
    case RSUB: return "-.";
    case RMUL: return "*.";
    case RPOW: return "^.";
    case RMIN: return "min.";
    case RMAX: return "max.";
    case RDIV: return "/";
    case RSQRT: return "sqrt";
    case REXP: return "exp";
    case RLN: return "ln";
    case RNROOT: return "nroot";
    case RLOG: return "log";
    case RSIN: return "sin";
    case RCOS: return "cos";
    case RTAN: return "tan";
    case RASIN: return "asin";
    case RACOS: return "acos";
    case RATAN: return "atan";
    case RSINH: return "sinh";
    case RCOSH: return "cosh";
    case RTANH: return "tanh";
    case RASINH: return "asinh";
    case RACOSH: return "acosh";
    case RATANH: return "atanh";
    case FLOOR: return "floor";
    case CEIL: return "ceil";
    case TRUNC: return "trunc";
    case INT2REAL: return "int2real";
    case BOOL2INT: return "bool2int";
    case INT2BOOL: return "int2bool";
    case UNION: return "∪";
    case INTERSECTION: return "∩";
    case DIFFERENCE: return "\\";
    case SYMMETRIC_DIFFERENCE: return "⊖";
    case COMPLEMENT: return "complement";
    case IN: return "∈";
    case SUBSET: return "⊂";
    case SUBSETEQ: return "⊆";
    case SUPSET: return "⊃";
    case SUPSETEQ: return "⊇";
    case CARD: return "card";
    case HULL: return "hull";
    case CONVEX: return "convex";
    case ZEQ: return "=";
    case ZNEQ: return "≠";
    case ZLEQ: return "≤";
    case ZGEQ: return "≥";
    case ZLT: return "<";
    case ZGT: return ">";
    case REQ: return "=.";
    case RNEQ: return "≠.";
    case RLEQ: return "≤.";
    case RGEQ: return "≥.";
    case RLT: return "<.";
    case RGT: return ">.";
    case EQ: return "=";
    case NEQ: return "≠";
    case LEQ: return "≤";
    case GEQ: return "≥";
    case LT: return "<";
    case GT: return ">";
    case AND: return "∧";
    case OR: return "∨";
    case IMPLY: return "⇒";
    case EQUIV: return "⇔";
    case NOT: return "¬";
    case XOR: return "⊕";
    case ITE: return "ite";
    case MAXIMIZE: return "maximize";
    case MINIMIZE: return "minimize";
    default:
      assert(false);
      return "<bug! unknown sig>";
    }
  }

  /** Textual name of the symbols (unambiguous, e.g., `zadd` and `radd`). */
  CUDA NI inline const char* string_of_sig_txt(Sig sig) {
    switch(sig) {
      case ZNEG: return "zneg";
      case ZABS: return "zabs";
      case ZADD: return "zadd";
      case ZSUB: return "zsub";
      case ZMUL: return "zmul";
      case ZPOW: return "zpow";
      case ZMIN: return "zmin";
      case ZMAX: return "zmax";
      case ZTDIV: return "ztdiv";
      case ZTMOD: return "ztmod";
      case ZFDIV: return "zfdiv";
      case ZFMOD: return "zfmod";
      case ZCDIV: return "zcdiv";
      case ZCMOD: return "zcmod";
      case ZEDIV: return "zediv";
      case ZEMOD: return "zemod";
      case RNEG: return "rneg";
      case RABS: return "rabs";
      case RADD: return "radd";
      case RSUB: return "rsub";
      case RMUL: return "rmul";
      case RPOW: return "rpow";
      case RMIN: return "rmin";
      case RMAX: return "rmax";
      case RDIV: return "rdiv";
      case RSQRT: return "rsqrt";
      case REXP: return "rexp";
      case RLN: return "rln";
      case RNROOT: return "rnroot";
      case RLOG: return "rlog";
      case RSIN: return "rsin";
      case RCOS: return "rcos";
      case RTAN: return "rtan";
      case RASIN: return "rasin";
      case RACOS: return "racos";
      case RATAN: return "ratan";
      case RSINH: return "rsinh";
      case RCOSH: return "rcosh";
      case RTANH: return "rtanh";
      case RASINH: return "rasinh";
      case RACOSH: return "racosh";
      case RATANH: return "ratanh";
      case UNION: return "union";
      case INTERSECTION: return "intersection";
      case DIFFERENCE: return "difference";
      case SYMMETRIC_DIFFERENCE: return "symmetric_difference";
      case IN: return "in";
      case SUBSET: return "subset";
      case SUBSETEQ: return "subseteq";
      case SUPSET: return "supset";
      case SUPSETEQ: return "supseteq";
      case ZEQ: return "zeq";
      case ZNEQ: return "zneq";
      case ZLEQ: return "zleq";
      case ZGEQ: return "zgeq";
      case ZLT: return "zlt";
      case ZGT: return "zgt";
      case REQ: return "req";
      case RNEQ: return "rneq";
      case RLEQ: return "rleq";
      case RGEQ: return "rgeq";
      case RLT: return "rlt";
      case RGT: return "rgt";
      case EQ: return "eq";
      case NEQ: return "neq";
      case LEQ: return "leq";
      case GEQ: return "geq";
      case LT: return "lt";
      case GT: return "gt";
      case AND: return "and";
      case OR: return "or";
      case IMPLY: return "imply";
      case EQUIV: return "equiv";
      case NOT: return "not";
      case XOR: return "xor";
      default: return string_of_sig(sig);
    }
  }

  CUDA NI inline constexpr bool is_prefix(Sig sig) {
    return sig == ZABS || sig == RABS || sig == ZMIN || sig == ZMAX || sig == RMIN || sig == RMAX
      || sig == RSQRT || sig == REXP || sig == RLN || sig == RNROOT || sig == RLOG
      || sig == RSIN || sig == RCOS || sig == RTAN || sig == RASIN || sig == RACOS || sig == RATAN
      || sig == RSINH || sig == RCOSH || sig == RTANH || sig == RASINH || sig == RACOSH || sig == RATANH
      || sig == FLOOR || sig == CEIL || sig == TRUNC || sig == INT2REAL || sig == BOOL2INT || sig == INT2BOOL
      || sig == COMPLEMENT || sig == CARD || sig == HULL || sig == CONVEX || sig == ITE || sig == MAXIMIZE || sig == MINIMIZE;
  }

  /** Integer arithmetic function symbols (`ZNEG`...`ZEMOD`). */
  CUDA NI inline constexpr bool is_z_arith(Sig sig) {
    return sig >= ZNEG && sig <= ZEMOD;
  }

  /** Real arithmetic function symbols (`RNEG`...`RATANH`). */
  CUDA NI inline constexpr bool is_r_arith(Sig sig) {
    return sig >= RNEG && sig <= RATANH;
  }

  /** Conversion symbols between Booleans, integers and real numbers. */
  CUDA NI inline constexpr bool is_conversion(Sig sig) {
    return sig == FLOOR || sig == CEIL || sig == TRUNC || sig == INT2REAL || sig == BOOL2INT || sig == INT2BOOL;
  }

  CUDA NI inline constexpr bool is_z_division(Sig sig) {
    return sig == ZTDIV || sig == ZEDIV || sig == ZFDIV || sig == ZCDIV;
  }

  CUDA NI inline constexpr bool is_z_modulus(Sig sig) {
    return sig == ZTMOD || sig == ZEMOD || sig == ZFMOD || sig == ZCMOD;
  }

  CUDA NI inline constexpr Sig corresponding_z_division(Sig sig) {
    switch(sig) {
      case ZTMOD: return ZTDIV;
      case ZEMOD: return ZEDIV;
      case ZFMOD: return ZFDIV;
      case ZCMOD: return ZCDIV;
      default:
        assert(false);
        return sig; // To silence compiler warning.
    }
  }

  CUDA NI inline constexpr bool is_division(Sig sig) {
    return sig == RDIV || is_z_division(sig);
  }

  CUDA NI inline constexpr bool is_modulo(Sig sig) {
    return is_z_modulus(sig);
  }

  CUDA NI inline constexpr bool is_associative(Sig sig) {
    return sig == ZADD || sig == ZMUL || sig == RADD || sig == RMUL
      || sig == ZMIN || sig == ZMAX || sig == RMIN || sig == RMAX
      || sig == AND || sig == OR || sig == EQUIV || sig == XOR
      || sig == UNION || sig == INTERSECTION;
  }

  CUDA NI inline constexpr bool is_commutative(Sig sig) {
    // All operators defined in `is_associative` are also commutative for now.
    return is_associative(sig) || sig == ZEQ || sig == REQ || sig == EQ;
  }

  CUDA NI inline constexpr bool is_z_comparison(Sig sig) {
    return sig >= ZEQ && sig <= ZGT;
  }

  CUDA NI inline constexpr bool is_r_comparison(Sig sig) {
    return sig >= REQ && sig <= RGT;
  }

  /** Polymorphic comparisons (`EQ`, `NEQ`, `LEQ`, `GEQ`, `LT`, `GT`). */
  CUDA NI inline constexpr bool is_polymorphic_comparison(Sig sig) {
    return sig >= EQ && sig <= GT;
  }

  /** Monomorphic comparisons over integers or real numbers. */
  CUDA NI inline constexpr bool is_arithmetic_comparison(Sig sig) {
    return is_z_comparison(sig) || is_r_comparison(sig);
  }

  CUDA NI inline constexpr bool is_logical(Sig sig) {
    return sig == AND || sig == OR || sig == IMPLY || sig == EQUIV || sig == NOT || sig == XOR;
  }

  CUDA NI inline constexpr bool is_predicate(Sig sig) {
    return sig == IN || sig == SUBSET || sig == SUBSETEQ || sig == SUPSET || sig == SUPSETEQ
      || is_arithmetic_comparison(sig) || is_polymorphic_comparison(sig);
  }

  /** \return The sort of the result of the symbol `sig`, or `{}` if it depends on the sorts of its arguments (set functions and `ITE`). */
  template <class Allocator>
  CUDA NI std::optional<Sort<Allocator>> result_sort_of(Sig sig) {
    using sort_t = Sort<Allocator>;
    if(is_z_arith(sig) || sig == FLOOR || sig == CEIL || sig == TRUNC || sig == BOOL2INT || sig == CARD) {
      return sort_t(sort_t::Int);
    }
    if(is_r_arith(sig) || sig == INT2REAL) {
      return sort_t(sort_t::Real);
    }
    if(is_predicate(sig) || is_logical(sig) || sig == CONVEX || sig == INT2BOOL || sig == MAXIMIZE || sig == MINIMIZE) {
      return sort_t(sort_t::Bool);
    }
    return {};
  }
}

namespace battery {
  template<>
  CUDA NI inline void print(const lala::Sig& sig) {
    printf("%s", lala::string_of_sig(sig));
  }
}

#endif
