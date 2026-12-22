#ifndef LALA_CORE_TERNARIZE_HPP
#define LALA_CORE_TERNARIZE_HPP

#include "ast.hpp"
#include "env.hpp"
#include "algorithm.hpp"
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace lala {

/** The constants of the ternary form are named variables:
 * - `__CONSTANT_<k>` for an integer `k` (`__CONSTANT_m<k>` for `-k`).
 * - `__CONSTANT_R_<readable>_<lb bits>_<ub bits>` for a real number approximated by the interval `[lb..ub]`, e.g. `__CONSTANT_R_2.5_4004000000000000_4004000000000000`.
 *   `<readable>` is only meant for humans, `m` stands for a minus sign and the exponent has no `+` (e.g. `m3.75`, `1em09`):
 *     - When `[lb..ub]` is the tightest approximation of a real number `r` (`lb = ub = r`, or `lb < r < ub` are two consecutive doubles), it is the shortest decimal number in `[lb..ub]`, which is `r` itself when `r` is a decimal literal with at most 15 significant digits.
 *       For instance, the literal `0.1` is approximated by `[0.09999999999999999167..0.10000000000000000555]` and is named `__CONSTANT_R_0.1_3fb9999999999999_3fb999999999999a`.
 *     - Otherwise, it is `<lb>_<ub>` where each bound is written with the shortest decimal representation that reads back to it (e.g. `m1_2` for `[-1..2]`).
 *   `<lb bits>` and `<ub bits>` are the IEEE 754 bit patterns of the doubles in 16 hexadecimal digits each: they make the name exact (two different intervals never share a name) and the value is recovered from them alone.
 * The temporary variables are anonymous (see `SymID::fresh`). A variable is immediate: no arena is needed. */
inline const std::string constant_prefix = "__CONSTANT_";
inline const std::string real_constant_prefix = "__CONSTANT_R_";

inline bool is_constant_var(Term x) {
  if(x.is_var() && x.var().is_named()) {
    return x.var().str().starts_with(constant_prefix);
  }
  return false;
}

inline bool is_real_constant_var(Term x) {
  return is_constant_var(x) && x.var().str().starts_with(real_constant_prefix);
}

inline bool is_int_constant_var(Term x) {
  return is_constant_var(x) && !is_real_constant_var(x);
}

inline std::string int_constant_name(logic_int v) {
  return constant_prefix + (v < 0 ? "m" : "") + std::to_string(v < 0 ? -v : v);
}

namespace impl::real_names {
  /** Number of characters of `<lb bits>_<ub bits>` at the end of a real constant name. */
  inline constexpr size_t bits_length = 16 + 1 + 16;

  /** Shortest decimal representation of `d` that reads back to `d`, with `m` instead of the minus signs (`-3.75` is `m3.75`, `1e-09` is `1em09`) and without `+`. */
  inline std::string readable_double(double d) {
    char buf[64];
    auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), d);
    assert(ec == std::errc());
    std::string res;
    for(char* c = buf; c != end; ++c) {
      if(*c == '-') { res += 'm'; }
      else if(*c != '+') { res += *c; }
    }
    return res;
  }

  /** The positive decimal number `d1.d2...dn * 10^exp` where `digits = d1d2...dn`, `d1 != 0` and `dn != 0` (unless the number is `d1`). */
  struct Decimal {
    std::string digits;
    int exp;
  };

  /** The exact value of the positive and finite double `d` (every double is a decimal number with at most 767 significant digits). */
  inline Decimal exact_decimal(double d) {
    assert(d > 0 && std::isfinite(d));
    char buf[800];
    auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific, 780);
    assert(ec == std::errc());
    std::string s(buf, end); // "d.ddd...e[+-]xx"
    size_t e = s.find('e');
    Decimal res{s.substr(0, 1) + s.substr(2, e - 2), std::stoi(s.substr(e + 1))};
    while(res.digits.size() > 1 && res.digits.back() == '0') { res.digits.pop_back(); }
    return res;
  }

  /** The smallest decimal number with at most `p` significant digits which is greater than or equal to `x`. */
  inline Decimal round_up(const Decimal& x, size_t p) {
    if(x.digits.size() <= p) { return x; }
    Decimal res{x.digits.substr(0, p), x.exp};
    // The discarded digits are not all zeros (`x.digits` has no trailing zero), so we add one unit in the last kept place.
    int i = static_cast<int>(p) - 1;
    while(i >= 0 && res.digits[i] == '9') { res.digits[i--] = '0'; }
    if(i < 0) { // 99...9 + 1 = 100...0
      res.digits = "1";
      res.exp++;
    }
    else {
      res.digits[i]++;
    }
    while(res.digits.size() > 1 && res.digits.back() == '0') { res.digits.pop_back(); }
    return res;
  }

  inline bool leq(const Decimal& a, const Decimal& b) {
    if(a.exp != b.exp) { return a.exp < b.exp; }
    for(size_t i = 0; i < std::max(a.digits.size(), b.digits.size()); ++i) {
      char da = i < a.digits.size() ? a.digits[i] : '0';
      char db = i < b.digits.size() ? b.digits[i] : '0';
      if(da != db) { return da < db; }
    }
    return true;
  }

  /** The decimal number with the fewest significant digits in `[lb..ub]`, and the smallest one among those (`0 < lb <= ub`, both finite).
   * For each number of significant digits `p`, the smallest decimal with `p` digits greater than or equal to `lb` is the only candidate. */
  inline Decimal shortest_decimal_in(double lb, double ub) {
    Decimal l = exact_decimal(lb);
    Decimal u = exact_decimal(ub);
    for(size_t p = 1; ; ++p) {
      Decimal c = round_up(l, p);
      if(leq(c, u)) { return c; } // terminates at the latest when `p = l.digits.size()`, then `c = l`.
    }
  }

  /** Fixed notation for exponents in [-4, 15], scientific notation otherwise (`1em09`, `6.02214076e23`). */
  inline std::string to_string(const Decimal& x) {
    const std::string& d = x.digits;
    if(x.exp >= 0 && x.exp <= 15) {
      size_t int_digits = x.exp + 1;
      if(d.size() <= int_digits) { return d + std::string(int_digits - d.size(), '0'); }
      return d.substr(0, int_digits) + "." + d.substr(int_digits);
    }
    if(x.exp < 0 && x.exp >= -4) {
      return "0." + std::string(-x.exp - 1, '0') + d;
    }
    char e[8];
    snprintf(e, sizeof(e), "%02d", std::abs(x.exp));
    return d.substr(0, 1) + (d.size() > 1 ? "." + d.substr(1) : "") + "e" + (x.exp < 0 ? "m" : "") + e;
  }

  /** The readable part of the name of the real constant `[lb..ub]` (see `real_constant_name`). */
  inline std::string readable_real(double lb, double ub) {
    bool tightest = std::isfinite(lb) && std::isfinite(ub) && (lb == ub || std::nextafter(lb, INFINITY) == ub);
    if(!tightest) {
      return lb == ub ? readable_double(lb) : readable_double(lb) + "_" + readable_double(ub);
    }
    if(lb <= 0 && 0 <= ub) { return "0"; }
    if(ub < 0) { return "m" + to_string(shortest_decimal_in(-ub, -lb)); }
    return to_string(shortest_decimal_in(lb, ub));
  }
}

/** The name of the variable `__CONSTANT_R_*` equal to the real number approximated by `r` (see `constant_prefix`). */
inline std::string real_constant_name(const logic_real& r) {
  double lb = battery::get<0>(r);
  double ub = battery::get<1>(r);
  uint64_t lb_bits = std::bit_cast<uint64_t>(lb);
  uint64_t ub_bits = std::bit_cast<uint64_t>(ub);
  std::string readable = impl::real_names::readable_real(lb, ub);
  char bits[impl::real_names::bits_length + 1];
  snprintf(bits, sizeof(bits), "%016llx_%016llx",
    static_cast<unsigned long long>(lb_bits), static_cast<unsigned long long>(ub_bits));
  return real_constant_prefix + readable + "_" + bits;
}

/** The value of an integer constant `__CONSTANT_<k>`. */
inline int value_of_constant(Term x) {
  assert(is_int_constant_var(x));
  std::string varname = x.var().str().substr(constant_prefix.size());
  varname[0] = varname[0] == 'm' ? '-' : varname[0];
  return std::stoi(varname);
}

/** The value of a real constant `__CONSTANT_R_*`, read from the bit patterns at the end of its name (the readable part is ignored). */
inline logic_real value_of_real_constant(Term x) {
  assert(is_real_constant_var(x));
  const std::string& name = x.var().str();
  assert(name.size() > real_constant_prefix.size() + impl::real_names::bits_length);
  std::string bits = name.substr(name.size() - impl::real_names::bits_length);
  double lb = std::bit_cast<double>(static_cast<uint64_t>(std::stoull(bits.substr(0, 16), nullptr, 16)));
  double ub = std::bit_cast<double>(static_cast<uint64_t>(std::stoull(bits.substr(17), nullptr, 16)));
  return battery::make_tuple(lb, ub);
}

/** `true` if the constant variable `x` is exactly `v`: the integer `v`, or the real interval `[v..v]`. */
inline bool constant_equals(Term x, int v) {
  if(is_int_constant_var(x)) {
    return value_of_constant(x) == v;
  }
  if(is_real_constant_var(x)) {
    auto r = value_of_real_constant(x);
    return battery::get<0>(r) == v && battery::get<1>(r) == v;
  }
  return false;
}

/** `x = (y <op> z)` (or `x <=> (y <op> z)`) where `x`, `y` and `z` are variables. */
template <class Alloc>
CUDA bool is_tnf(const FormulaArena<Alloc>& arena, Term term) {
  return arena.is_binary(term) && arena.child(term, 0).is_var() &&
    (arena.op(term) == sig::ZEQ || arena.op(term) == sig::EQUIV) &&
    arena.is_binary(arena.child(term, 1)) && arena.child(term, 1, 0).is_var() &&
    arena.child(term, 1, 1).is_var();
}

namespace impl {
  inline bool is_neq(SymID sig) {
    return sig == sig::ZNEQ || sig == sig::RNEQ || sig == sig::NEQ;
  }

  inline bool is_ternary_op(SymID sig) {
    return sig == sig::ZMAX || sig == sig::ZMIN || sig == sig::ZEQ || sig == sig::ZLEQ || sig == sig::REQ || sig == sig::RLEQ
      || (is_builtin(sig) && !is_logical(sig) && !is_predicate(sig) && !is_z_modulus(sig) && !is_conversion(sig));
  }

  /** `<=`, `>=`, `<` or `>`, over integers or real numbers. */
  inline bool is_order(SymID sig) {
    return sig == sig::ZLEQ || sig == sig::ZGEQ || sig == sig::ZLT || sig == sig::ZGT
        || sig == sig::RLEQ || sig == sig::RGEQ || sig == sig::RLT || sig == sig::RGT;
  }
}

/** A constraint is in extended ternary form if it is either unary (without `sig::NEQ`, `sig::IN`) or of the form `x = (y <op> z)`. */
template <class Alloc>
bool is_extended_ternary_form(const FormulaArena<Alloc>& arena, Term term) {
  using impl::is_neq;
  using impl::is_ternary_op;
  int vars = num_vars(arena, term);
  auto is_var_op_var = [&](Term g) {
    return arena.is_binary(g) && is_ternary_op(arena.op(g)) && arena.child(g, 0).is_var() && arena.child(g, 1).is_var();
  };
  if(vars == 1) {
    if(arena.is_exists(term)) {
      return true;
    }
    if(!arena.is_binary(term) || is_neq(arena.op(term)) || arena.op(term) == sig::IN) {
      return false;
    }
    Term l = arena.child(term, 0);
    Term r = arena.child(term, 1);
    return (l.is_var() || r.is_var()) && (arena.is_constant(l) || arena.is_constant(r));
  }
  return vars == 3 && arena.is_binary(term) && arena.op(term) == sig::ZEQ &&
    ((arena.child(term, 0).is_var() && is_var_op_var(arena.child(term, 1)))
  || (arena.child(term, 1).is_var() && is_var_op_var(arena.child(term, 0))));
}

namespace impl {

/** The ternarization of the formula held by a `FormulaArena` (see `ternarize`).
 * The new terms are added to the arena, and `create` replaces the roots: the existentials, then the constraints.
 * The existentials and the constraints already in extended ternary form keep their reference. */
template <class Alloc, class Env>
class Ternarizer
{
public:
  using arena_type = FormulaArena<Alloc>;

private:
  arena_type& arena;
  const Env& env;
  /** `true` if the ternary form is for a store of integers, `false` for a store of floating-point numbers (see `ternarize`). */
  bool is_using_z;
  battery::vector<Term, Alloc> conjunction;
  battery::vector<Term, Alloc> existentials;
  /** `exists_pos[s]` is the position in `existentials` of the variable whose symbol has the identifier `s`, or -1. */
  std::vector<int> exists_pos;

  void set_exists_pos(SymID x, int pos) {
    assert(x.is_valid());
    if(exists_pos.size() <= static_cast<size_t>(x.id())) {
      exists_pos.resize(std::max(static_cast<size_t>(x.id()) + 1, SymbolTable::instance().size()), -1);
    }
    exists_pos[x.id()] = pos;
  }

  std::optional<int> exists_pos_of(SymID x) const {
    if(x.is_valid() && static_cast<size_t>(x.id()) < exists_pos.size() && exists_pos[x.id()] != -1) {
      return exists_pos[x.id()];
    }
    return {};
  }

  Term mk(SymID sig, std::initializer_list<Term> cs) { return arena.make(sig, cs); }

  Term introduce_var(SymID var_name, const Sort<Alloc>& sort) {
    assert(!env.contains(var_name));
    assert(!exists_pos_of(var_name).has_value());
    existentials.push_back(arena.make_exists(var_name, sort));
    set_exists_pos(var_name, existentials.size() - 1);
    return Term::var(var_name);
  }

  /** Temporary variables are anonymous: they take no space in the `SymbolTable`. */
  Term introduce_int_var() { return introduce_var(SymID::fresh(), Sort<Alloc>(Sort<Alloc>::Int)); }
  Term introduce_bool_var() { return introduce_var(SymID::fresh(), Sort<Alloc>(Sort<Alloc>::Bool)); }
  Term introduce_real_var() { return introduce_var(SymID::fresh(), Sort<Alloc>(Sort<Alloc>::Real)); }

  /** The temporary variable holding the result of the arithmetic symbol `s`: a real for a real symbol (e.g., `sig::RADD`).
   * Otherwise, an integer over a store of integers, and a real over a store of floating-point numbers. */
  Term introduce_arith_var(SymID s) {
    return is_r_arith(s) || !is_using_z ? introduce_real_var() : introduce_int_var();
  }

  /** The temporary variable holding the truth value of a predicate or a connective: a Boolean over a store of integers, a real (in {0,1}) over a store of floating-point numbers. */
  Term introduce_truth_var() {
    return is_using_z ? introduce_bool_var() : introduce_real_var();
  }

  /** The number `v` in the carrier of the store: the integer `v`, or the real `[v..v]` over floating-point numbers.
   * It is used for the truth values `0` and `1`, and for the comparisons with `0` introduced by the ternarization. */
  Term literal(int v) {
    return is_using_z ? arena.make_int(v) : arena.make_real(v, v);
  }

  bool is_number(Term term) const {
    return arena.is_int(term) || arena.is_real(term);
  }

  /** The number named by the constant variable `x`. */
  Term constant_of(Term x) {
    if(is_real_constant_var(x)) {
      auto [lb, ub] = value_of_real_constant(x);
      return arena.make_real(lb, ub);
    }
    return arena.make_int(value_of_constant(x));
  }

public:
  /** The environment is helpful to recover the sort of the free variables. */
  Ternarizer(arena_type& arena, const Env& env, bool is_using_z = true):
    arena(arena), env(env), is_using_z(is_using_z), conjunction(arena.get_allocator()), existentials(arena.get_allocator()) {}

  /** The variable `__CONSTANT_<k>` (`__CONSTANT_R_*` for a real), which is equal to `term`, an integer, Boolean or real constant.
   * If this variable already exists, it is returned. */
  Term ternarize_constant(Term term) {
    bool real = arena.is_real(term);
    SymID var_name(real ? real_constant_name(arena.real(term)) : int_constant_name(arena.to_z(term)));
    if(exists_pos_of(var_name).has_value() || env.contains(var_name)) {
      return Term::var(var_name);
    }
    auto sort = arena.sort(term);
    Term var = introduce_var(var_name, *sort);
    conjunction.push_back(mk(real ? sig::REQ : sig::ZEQ, {var, term}));
    return var;
  }

private:
  /** Push the unary constraint `x <s> k` where one of `y`, `z` is the variable `x` and the other is the number `k`: the variable is written first. */
  void push_bound(Term y, SymID s, Term z) {
    if(is_number(y)) {
      conjunction.push_back(mk(converse_comparison(s), {z, y}));
    }
    else {
      conjunction.push_back(mk(s, {y, z}));
    }
  }

  /** Push a unary constraint instead of the ternary constraint `x = y <s> z` when `x` and exactly one of `y`, `z` are constants:
   * `1 = (y <= k)` is `y <= k`, `0 = (y <= k)` is `y > k` and `1 = (y = k)` is `y = k` (and similarly over real numbers with `<=.` and `=.`).
   * The constant `k` is replaced by its value, an interval for a real number: the interpretation of the unary constraint can over-approximate it.
   * `0 = (y = k)` is not simplified since `!=` is not a bound. */
  bool simplify_to_unary(Term x, Term y, SymID s, Term z) {
    if(!is_constant_var(x) || is_constant_var(y) == is_constant_var(z)) {
      return false;
    }
    bool leq = s == sig::ZLEQ || s == sig::RLEQ;
    bool eq = s == sig::ZEQ || s == sig::REQ;
    Term yv = is_constant_var(y) ? constant_of(y) : y;
    Term zv = is_constant_var(z) ? constant_of(z) : z;
    if((leq || eq) && constant_equals(x, 1)) {
      push_bound(yv, s, zv);
      return true;
    }
    if(leq && constant_equals(x, 0)) {
      push_bound(yv, s == sig::ZLEQ ? sig::ZGT : sig::RGT, zv);
      return true;
    }
    return false;
  }

  /** Push the ternary constraint `x = y <s> z`, and return `x`. */
  Term push_ternary(Term x, Term y, SymID s, Term z) {
    if(simplify_to_unary(x, y, s, z)) {
      return x;
    }
    // x = y - z ~~> y = x + z
    if(s == sig::ZSUB || s == sig::RSUB) {
      conjunction.push_back(mk(sig::ZEQ, {y, mk(s == sig::ZSUB ? sig::ZADD : sig::RADD, {x, z})}));
      return x;
    }
    conjunction.push_back(mk(sig::ZEQ, {x, mk(s, {y, z})}));
    return x;
  }

  /** Push the ternary form of `t0 <=> not (y <s> z)`: `0 = (y <s> z)` at toplevel, otherwise `(not t0) = (y <s> z)`.
   * Over floating-point numbers, the propagation of `0 = (y <= z)` is `y >= z` (the bound is closed), and `0 = (y = z)` does not prune. */
  Term push_negated(Term t0, Term y, SymID s, Term z, bool toplevel) {
    if(toplevel) {
      return push_ternary(ternarize_constant(literal(0)), y, s, z);
    }
    push_ternary(ternarize(mk(sig::NOT, {t0})), y, s, z);
    return t0;
  }

  Term ternarize_unary(Term term, bool toplevel = false) {
    Term x = ternarize(arena.child(term, 0));
    SymID s = arena.op(term);
    switch(s) {
      // -x ~~> t = 0 - x
      case sig::ZNEG: return push_ternary(introduce_arith_var(s), ternarize(literal(0)), sig::ZSUB, x);
      case sig::RNEG: return push_ternary(introduce_real_var(), ternarize(arena.make_real(0.0, 0.0)), sig::RSUB, x);
      // |x| ~~> t1 = 0 - x /\ t2 = max(x, t1) /\ t2 >= 0
      case sig::ZABS: {
        Term t1 = ternarize(mk(sig::ZNEG, {x}));
        Term t2 = introduce_arith_var(s);
        compute(mk(sig::ZEQ, {t2, mk(sig::ZMAX, {x, t1})}));
        compute(mk(sig::ZGEQ, {t2, arena.make_int(0)}));
        return t2;
      }
      case sig::RABS: {
        Term t1 = ternarize(mk(sig::RNEG, {x}));
        Term t2 = introduce_real_var();
        compute(mk(sig::ZEQ, {t2, mk(sig::RMAX, {x, t1})}));
        compute(mk(sig::RGEQ, {t2, arena.make_real(0.0, 0.0)}));
        return t2;
      }
      // not x ~~> ternarize(x = 0) ~~> t = (x = 0)
      case sig::NOT: {
        // At toplevel, `not x` holds when `x = 0` (a Boolean is in {0,1}).
        if(toplevel) {
          compute(mk(sig::ZEQ, {x, literal(0)}));
          return x;
        }
        return ternarize(mk(sig::ZEQ, {x, literal(0)}));
      }
      // In the ternary form, Booleans are integers in {0,1}, hence `bool2int(x)` is `x`.
      case sig::BOOL2INT: return x;
      // The integers are real numbers, hence `int2real(x)` is `x`.
      case sig::INT2REAL: return x;
      // int2bool(x) ~~> ternarize(x != 0)
      case sig::INT2BOOL: return ternarize(mk(sig::ZNEQ, {x, literal(0)}), toplevel);
      case sig::MINIMIZE:
      case sig::MAXIMIZE: {
        conjunction.push_back(mk(s, {x}));
        return x;
      }
      default: {
        printf("%% Detected during ternarization (during preprocessing): Unary operator %s not supported\n", string_of_sig(s));
        printf("%% In formula: "); arena.print(term); printf("\n");
        exit(EXIT_FAILURE);
      }
    }
  }

  bool is_boolean(Term term) {
    assert(term.is_var());
    auto pos = exists_pos_of(term.var());
    if(pos.has_value()) {
      return arena.exists_sort(existentials[*pos]).is_bool();
    }
    auto var_opt = env.variable_of(term.var());
    if(var_opt.has_value()) {
      return var_opt->get().sort.is_bool();
    }
    assert(false); // undeclared variable.
    return false;
  }

  /** A function application which is the right side of `x = (y <op> z)` once ternarized: binary, or n-ary with an associative symbol (split in two halves as in `ternarize_nary`). */
  bool is_application(Term term) const {
    return arena.is_binary(term) || (arena.is_builtin(term) && arena.arity(term) > 2 && is_associative(arena.op(term)));
  }

  Term ternarize_binary(Term term, bool toplevel) {
    if(arena.op(term) == sig::IN && arena.child(term, 0).is_var() && arena.is_set(arena.child(term, 1))) {
      if(toplevel) {
        compute(decompose_in_constraint(arena, term));
        // The decomposition of `x in S` does not capture the approximation `x >= min(S) /\ x <= max(S)`.
        // Therefore, we still give this unary constraint to the interval store in order to over-approximate it,
        // unless the decomposition is also a unary constraint.
        if(arena.arity(arena.child(term, 1)) > 1) {
          conjunction.push_back(term);
        }
        return Term::boolean(true);
      }
      else {
        return ternarize(decompose_in_constraint(arena, term), toplevel);
      }
    }
    // At toplevel, the order `u <s> k` between a term `u` and a number `k` is a bound on the variable `t` of `u`, e.g. `x + y <= 5` is `t = x + y /\ t <= 5`.
    // We push it before creating the constants `k` and `1` of the ternary form `1 = (t <= k)`, which would not be used.
    if(toplevel && is_order(arena.op(term)) && is_number(arena.child(term, 0)) != is_number(arena.child(term, 1))) {
      int k = is_number(arena.child(term, 0)) ? 0 : 1;
      Term t = ternarize(arena.child(term, 1 - k));
      if(t.is_var() && !is_constant_var(t)) {
        push_bound(k == 1 ? t : arena.child(term, 0), arena.op(term), k == 1 ? arena.child(term, 1) : t);
        return t;
      }
      // Otherwise (`t` is a constant), we keep the ternary form below, with `u` replaced by `t` to not ternarize it twice.
      term = k == 1 ? mk(arena.op(term), {t, arena.child(term, 1)}) : mk(arena.op(term), {arena.child(term, 0), t});
    }
    Term t0;
    Term t1;
    Term t2;
    bool almost_ternary = false;
    // We first handle "almost ternarized" constraints.
    // If the symbol is already an equality with a variable (or a constant) on one side and a function application on the other side, we only need to ternarize the application: `t0` is this variable.
    // The equality can be over integers (`sig::ZEQ`), Booleans (`sig::EQUIV`) or real numbers (`sig::REQ`): in the ternary form, `x = (y <op> z)` is always written with `sig::ZEQ`, its meaning being given by `<op>`.
    // This is only valid at toplevel: below, the equality is reified (`t = (x = y op z)`), as any other predicate.
    SymID eq = arena.op(term);
    if(toplevel && (eq == sig::EQUIV || eq == sig::ZEQ || eq == sig::REQ)) {
      auto is_atom = [&](Term g) { return g.is_var() || arena.is_constant(g); };
      Term l = arena.child(term, 0);
      Term r = arena.child(term, 1);
      if((is_atom(l) && is_application(r)) || (is_atom(r) && is_application(l))) {
        int app = is_application(r) ? 1 : 0;
        Term application = arena.child(term, app);
        // A membership (`sig::IN`) on the right side is decomposed, and ternarized again.
        if(arena.op(application) == sig::IN) {
          return ternarize(mk(eq, {arena.child(term, 1 - app), decompose_in_constraint(arena, application)}), toplevel);
        }
        t0 = ternarize(arena.child(term, 1 - app));
        if(!arena.is_binary(application)) {
          auto [tl, tr] = binarize_middle(application);
          application = mk(arena.op(application), {tl, tr});
        }
        term = application;
        toplevel = false;
        almost_ternary = true;
      }
    }
    SymID s = arena.op(term);
    t1 = ternarize(arena.child(term, 0));
    t2 = ternarize(arena.child(term, 1));
    // We introduce a new temporary variable `t0`.
    // Its sort is decided by the result of the operator, the store (`is_using_z`), and whether we are at toplevel or not.
    if(!almost_ternary) {
      // We don't need to create t0 for these formulas at toplevel.
      if(toplevel && (s == sig::ZNEQ || s == sig::RNEQ || s == sig::XOR || s == sig::IMPLY
        || s == sig::ZGT || s == sig::RGT || s == sig::ZLT || s == sig::RLT)) {}
      else if(is_logical(s) || is_predicate(s)
        || ((s == sig::ZMIN || s == sig::ZMAX) && is_boolean(t1) && is_boolean(t2)))
      {
        t0 = toplevel ? ternarize_constant(literal(1)) : introduce_truth_var();
      }
      else {
        t0 = toplevel ? ternarize_constant(literal(1)) : introduce_arith_var(s);
      }
    }
    switch(s) {
      case sig::AND:
      case sig::ZMIN: return push_ternary(t0, t1, sig::ZMIN, t2);
      case sig::OR:
      case sig::ZMAX: return push_ternary(t0, t1, sig::ZMAX, t2);
      // The comparisons are rewritten with `=` and `<=` only (`=.` and `<=.` over real numbers).
      case sig::ZEQ:
      case sig::EQUIV: return push_ternary(t0, t1, sig::ZEQ, t2);
      case sig::REQ: return push_ternary(t0, t1, sig::REQ, t2);
      // x xor y ~~> t1 = not t2 /\ t1 = (x = y)
      case sig::ZNEQ:
      case sig::XOR: return push_negated(t0, t1, sig::ZEQ, t2, toplevel);
      case sig::RNEQ: return push_negated(t0, t1, sig::REQ, t2, toplevel);
      case sig::IMPLY: return ternarize(mk(sig::OR, {mk(sig::NOT, {t1}), t2}), toplevel);
      case sig::ZLEQ:
      case sig::RLEQ: return push_ternary(t0, t1, s, t2);
      // x >= y ~~> y <= x
      case sig::ZGEQ: return push_ternary(t0, t2, sig::ZLEQ, t1);
      case sig::RGEQ: return push_ternary(t0, t2, sig::RLEQ, t1);
      // x > y ~~> !(x <= y)
      case sig::ZGT: return push_negated(t0, t1, sig::ZLEQ, t2, toplevel);
      case sig::RGT: return push_negated(t0, t1, sig::RLEQ, t2, toplevel);
      // x < y ~~> y > x ~~> !(y <= x)
      case sig::ZLT: return push_negated(t0, t2, sig::ZLEQ, t1, toplevel);
      case sig::RLT: return push_negated(t0, t2, sig::RLEQ, t1, toplevel);
      case sig::ZTMOD:
      case sig::ZEMOD:
      case sig::ZFMOD:
      case sig::ZCMOD: {
        // x mod y ~~> x - y * (x div y), i.e. x mod y = t ~~> x = t + y * (x div y); the value of the modulo is `t`, not `x`.
        SymID div_sig = corresponding_z_division(s);
        push_ternary(t1, t0, sig::ZADD, ternarize(mk(sig::ZMUL, {t2, mk(div_sig, {t1, t2})}), false));
        return t0;
      }
      default: {
        return push_ternary(t0, t1, s, t2);
      }
    }
  }

  std::pair<Term, Term> binarize_middle(Term term) {
    size_t n = arena.arity(term);
    assert(n > 2);
    SymID s = arena.op(term);
    battery::vector<Term, Alloc> left(arena.get_allocator());
    battery::vector<Term, Alloc> right(arena.get_allocator());
    size_t i;
    for(i = 0; i < n / 2; ++i) {
      left.push_back(arena.child(term, i));
    }
    for(; i < n; ++i) {
      right.push_back(arena.child(term, i));
    }
    Term l = left.size() == 1 ? left.back() : arena.make(s, battery::span<const Term>(left.data(), left.size()));
    Term r = right.size() == 1 ? right.back() : arena.make(s, battery::span<const Term>(right.data(), right.size()));
    Term tl = ternarize(l);
    Term tr = ternarize(r);
    return {tl, tr};
  }

  Term ternarize_nary(Term term, bool toplevel) {
    SymID s = arena.op(term);
    size_t n = arena.arity(term);
    if(is_associative(s)) {
      auto [t1, t2] = binarize_middle(term);
      return ternarize(mk(s, {t1, t2}), toplevel);
    }
    Term tmp = ternarize(mk(s, {arena.child(term, 0), arena.child(term, 1)}));
    for(size_t i = 2; i + 1 < n; i++) {
      tmp = ternarize(mk(s, {tmp, arena.child(term, i)}));
    }
    return ternarize(mk(s, {tmp, arena.child(term, n - 1)}), toplevel);
  }

  Term ternarize(Term term, bool toplevel = false) {
    if(term.is_var()) {
      // At toplevel, a Boolean variable (in {0,1}) holds when `term = 1`.
      if(toplevel) {
        compute(mk(sig::ZEQ, {term, arena.make_int(1)}));
      }
      return term;
    }
    else if(term.is_bool() || arena.is_int(term)) {
      if(toplevel) {
        // A false constraint makes the formula unsatisfiable: it must be kept (a true constraint can be dropped).
        if(arena.to_z(term) == 0) {
          conjunction.push_back(Term::boolean(false));
          return Term::boolean(false);
        }
        return Term::boolean(true);
      }
      return ternarize_constant(term);
    }
    else if(arena.is_real(term)) {
      if(toplevel) {
        // As an integer, a real number holds when it is different from 0: it is false only if it is exactly 0, and dropped otherwise.
        auto [lb, ub] = arena.real(term);
        if(lb == 0 && ub == 0) {
          conjunction.push_back(Term::boolean(false));
          return Term::boolean(false);
        }
        return Term::boolean(true);
      }
      return ternarize_constant(term);
    }
    else if(arena.is_set(term)) {
      return term;
    }
    else if(arena.is_unary(term)) {
      return ternarize_unary(term, toplevel);
    }
    else if(arena.is_binary(term)) {
      return ternarize_binary(term, toplevel);
    }
    else if(arena.is_app(term) && is_builtin(arena.op(term)) && arena.arity(term) > 2) {
      return ternarize_nary(term, toplevel);
    }
    printf("%% Detected during ternarization (during preprocessing): unsupported formula.");
    arena.print(term);
    printf("\n");
    exit(EXIT_FAILURE);
  }

public:
  void compute(Term term) {
    if(arena.is_app_of(term, sig::AND)) {
      size_t n = arena.arity(term);
      for(size_t i = 0; i < n; ++i) {
        compute(arena.child(term, i));
      }
    }
    else if(arena.is_exists(term)) {
      existentials.push_back(term);
      set_exists_pos(arena.exists_var(term), existentials.size() - 1);
    }
    // Either it is unary, an extended formula or already in ternary form, or it must be ternarized.
    else if(!(arena.is_app(term) && !is_builtin(arena.op(term))) && !is_extended_ternary_form(arena, term)) {
      ternarize(term, true);
    }
    else {
      conjunction.push_back(term);
    }
  }

  /** Replace the roots of the arena by the existentials and the constraints in ternary form. */
  void create() {
    arena.clear_roots();
    for(size_t i = 0; i < existentials.size(); ++i) {
      arena.push_root(existentials[i], false);
    }
    for(size_t i = 0; i < conjunction.size(); ++i) {
      arena.push_root(conjunction[i], false);
    }
  }
};

} // namespace impl

/**
 * The stage `ternarize`: the formula held by `arena` (the conjunction of its roots) is transformed into a conjunction of formulas of this form:
 * 1. `x <op> c` where `c` is a constant.
 * 2. `x = (y <op> z)` where `<op>` is a binary arithmetic operator or a comparison (`sig::ZEQ`, `sig::ZLEQ`, and `sig::REQ`, `sig::RLEQ` over real numbers).
 *    The equality is always written `sig::ZEQ`: the meaning of the constraint is given by `<op>`.
 * This ternary form is used by the lala-pc/PIR solver.
 * In this form, Booleans are integers in {0,1}: `sig::BOOL2INT` is erased and `sig::INT2BOOL(x)` becomes `x != 0`; integers are real numbers: `sig::INT2REAL` is erased.
 * An integer is not a Boolean: in a Boolean context, an integer must be converted with `sig::INT2BOOL` (as in a well-sorted formula, see `is_wellformed`).
 * The roots are replaced by the existentials and the constraints of the ternary form, whose new terms are written in the same arena.
 * The temporary variables are anonymous (`SymID::fresh`), and each constant `k` is a variable `__CONSTANT_<k>` (`__CONSTANT_R_*` for a real number, see `constant_prefix`); `constants` are introduced first.
 * `is_using_z` is `true` when the ternary form is interpreted in a store of integers, and `false` in a store of floating-point numbers.
 * In the latter case, every temporary variable is a real (also the truth values of the predicates), and so are the truth constants `0` and `1`.
 */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
void ternarize(FormulaArena<Alloc>& arena, const Env& env = Env(), const std::vector<int>& constants = {}, bool is_using_z = true) {
  impl::Ternarizer<Alloc, Env> ternarizer(arena, env, is_using_z);
  for(int c : constants) {
    ternarizer.ternarize_constant(arena.make_int(c));
  }
  battery::vector<Term, Alloc> input(arena.get_allocator());
  input.reserve(arena.roots().size());
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    input.push_back(arena.roots()[i]);
  }
  for(size_t i = 0; i < input.size(); ++i) {
    ternarizer.compute(input[i]);
  }
  ternarizer.create();
}

} // namespace lala

#endif // LALA_CORE_TERNARIZE_HPP
