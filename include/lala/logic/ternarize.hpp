#ifndef LALA_CORE_TERNARIZE_HPP
#define LALA_CORE_TERNARIZE_HPP

#include "ast.hpp"
#include "env.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace lala {

/** Constants introduced by the ternarization are named after their value:
 * - `__CONSTANT_Z_<v>` for an integer `v` (`m` stands for the minus sign, e.g. `__CONSTANT_Z_m5`).
 * - `__CONSTANT_R_<readable>_<lb bits>_<ub bits>` for a real number approximated by `[lb..ub]`, e.g. `__CONSTANT_R_2.5_4004000000000000_4004000000000000`.
 *   `<readable>` is only meant for humans, `m` stands for a minus sign and the exponent has no `+` (e.g. `m3.75`, `1em09`):
 *     - When `[lb..ub]` is the tightest approximation of a real number `r` (`lb = ub = r`, or `lb < r < ub` are two consecutive doubles), it is the shortest decimal number in `[lb..ub]`, which is `r` itself when `r` is a decimal literal with at most 15 significant digits.
 *       For instance, the literal `0.1` is approximated by `[0.09999999999999999167..0.10000000000000000555]` and is named `__CONSTANT_R_0.1_3fb9999999999999_3fb999999999999a`.
 *     - Otherwise, it is `<lb>_<ub>` where each bound is written with the shortest decimal representation that reads back to it (e.g. `m1_2` for `[-1..2]`).
 *   `<lb bits>` and `<ub bits>` are the IEEE 754 bit patterns of the doubles in 16 hexadecimal digits each, they make the name exact (two different intervals never share a name) and the value is recovered from them alone. */
inline const std::string int_constant_prefix = "__CONSTANT_Z_";
inline const std::string real_constant_prefix = "__CONSTANT_R_";

template <class F>
bool is_constant_var(const F& x) {
  if(x.is(F::LV)) {
    return x.lv().str().starts_with("__CONSTANT_");
  }
  return false;
}

template <class F>
bool is_int_constant_var(const F& x) {
  return x.is(F::LV) && x.lv().str().starts_with(int_constant_prefix);
}

template <class F>
bool is_real_constant_var(const F& x) {
  return x.is(F::LV) && x.lv().str().starts_with(real_constant_prefix);
}

inline std::string int_constant_name(logic_int v) {
  return int_constant_prefix + (v < 0 ? "m" : "") + std::to_string(v < 0 ? -v : v);
}

namespace impl {
  /** Number of characters of `<lb bits>_<ub bits>` at the end of a real constant name. */
  inline constexpr size_t real_constant_bits_length = 16 + 1 + 16;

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
    /** The discarded digits are not all zeros (`x.digits` has no trailing zero), so we add one unit in the last kept place. */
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

inline std::string real_constant_name(const logic_real& r) {
  double lb = battery::get<0>(r);
  double ub = battery::get<1>(r);
  uint64_t lb_bits = std::bit_cast<uint64_t>(lb);
  uint64_t ub_bits = std::bit_cast<uint64_t>(ub);
  std::string readable = impl::readable_real(lb, ub);
  char bits[impl::real_constant_bits_length + 1];
  snprintf(bits, sizeof(bits), "%016llx_%016llx",
    static_cast<unsigned long long>(lb_bits), static_cast<unsigned long long>(ub_bits));
  return real_constant_prefix + readable + "_" + bits;
}

/** The value of an integer constant `__CONSTANT_Z_*`. */
template <class F>
int value_of_constant(const F& x) {
  assert(is_int_constant_var(x));
  std::string varname = x.lv().str().substr(int_constant_prefix.size());
  varname[0] = varname[0] == 'm' ? '-' : varname[0];
  return std::stoi(varname);
}

/** The value of a real constant `__CONSTANT_R_*`. */
template <class F>
logic_real value_of_real_constant(const F& x) {
  assert(is_real_constant_var(x));
  /** The readable part is ignored: the value is read from the bit patterns at the end of the name. */
  const std::string& name = x.lv().str();
  assert(name.size() > real_constant_prefix.size() + impl::real_constant_bits_length);
  std::string bits = name.substr(name.size() - impl::real_constant_bits_length);
  double lb = std::bit_cast<double>(static_cast<uint64_t>(std::stoull(bits.substr(0, 16), nullptr, 16)));
  double ub = std::bit_cast<double>(static_cast<uint64_t>(std::stoull(bits.substr(17), nullptr, 16)));
  return battery::make_tuple(lb, ub);
}

/** The constant formula named by the constant variable `x` (integer or real). */
template <class F>
F constant_of(const F& x) {
  if(is_real_constant_var(x)) {
    return F::make_real(value_of_real_constant(x));
  }
  return F::make_z(value_of_constant(x));
}

/** `true` if the constant variable `x` is exactly `v`, either as the integer `v` or as the real interval `[v..v]`. */
template <class F>
bool constant_equals(const F& x, int v) {
  if(is_int_constant_var(x)) {
    return value_of_constant(x) == v;
  }
  if(is_real_constant_var(x)) {
    auto r = value_of_real_constant(x);
    return battery::get<0>(r) == v && battery::get<1>(r) == v;
  }
  return false;
}

template <class F>
CUDA bool is_tnf(const F& f) {
  return f.is_binary() && f.seq(0).is_variable() &&
    (f.sig() == ZEQ || f.sig() == EQUIV) &&
    f.seq(1).is_binary() && f.seq(1).seq(0).is_variable() &&
    f.seq(1).seq(1).is_variable();
}

namespace impl {

template <class F, class Env>
class Ternarizer
{
public:
  using allocator_type = battery::standard_allocator;

  static bool is_neq(Sig sig) {
    return sig == ZNEQ || sig == RNEQ || sig == NEQ;
  }

  /** A constraint is in extended ternary form if it is either unary (without NEQ, IN) or of the form `x = (y <op> z)`. */
  static bool is_extended_ternary_form(const F& f) {
    int vars = num_vars(f);
    return (vars == 1 && (f.is(F::E) || (f.is_binary() && !is_neq(f.sig()) && f.sig() != IN && (f.seq(0).is_variable() || f.seq(1).is_variable()) && (f.seq(0).is_constant() || f.seq(1).is_constant())))) ||
      (vars == 3 && f.is_binary() && f.sig() == ZEQ &&
         ((f.seq(0).is_variable() && f.seq(1).is_binary() && is_ternary_op(f.seq(1).sig()) && f.seq(1).seq(0).is_variable() && f.seq(1).seq(1).is_variable())
       || (f.seq(1).is_variable() && f.seq(0).is_binary() && is_ternary_op(f.seq(0).sig()) && f.seq(0).seq(0).is_variable() && f.seq(0).seq(1).is_variable())));
  }

  static bool is_ternary_op(Sig sig) {
    return sig == ZMAX || sig == ZMIN || sig == ZEQ || sig == ZLEQ || (!is_logical(sig) && !is_predicate(sig) && !is_z_modulus(sig) && !is_conversion(sig));
  }

private:
  void introduce_existing_var(const std::string& varname) {
    if(varname.starts_with("__VAR_Z_")) {
      introduced_int_vars = std::max((unsigned int)std::stoul(varname.substr(8))+1, introduced_int_vars);
    }
    else if(varname.starts_with("__VAR_B_")) {
      introduced_bool_vars = std::max((unsigned int)std::stoul(varname.substr(8))+1, introduced_bool_vars);
    }
    else if(varname.starts_with("__VAR_R_")) { 
      introduced_real_vars = std::max((unsigned int)std::stoul(varname.substr(8))+1, introduced_real_vars);
    }
  }

public:
  /** The environment is helpful to recover the sort of the free variables. 
      const bool is_using_z: it is an indicator to represent whether the underlying abstract domain is over integer or not.
  */
  Ternarizer(const Env& env, const bool is_using_z):
    introduced_int_vars(0),
    introduced_bool_vars(0),
    introduced_real_vars(0), 
    introduced_constants(0),
    is_using_z(is_using_z),
    env(env)
  {
    /** We skip all the temporary variables already created in the environment. */
    for(int i = 0; i < env.num_vars(); ++i) {
      introduce_existing_var(env[i].name.str());
    }
  }

private:
  const Env& env;
  battery::vector<F, allocator_type> conjunction;
  battery::vector<F, allocator_type> existentials;
  /** The position in `existentials` of each variable. */
  std::unordered_map<SymID, int> name2exists;
  unsigned int introduced_int_vars;
  unsigned int introduced_bool_vars;
  unsigned int introduced_real_vars; 
  unsigned int introduced_constants;
  bool is_using_z;

  F introduce_var(const std::string& name, auto sort, bool constant) {
    SymID var_name(name);
    assert(!env.contains(var_name));
    existentials.push_back(F::make_exists(UNTYPED, var_name, sort));
    assert(!name2exists.contains(var_name));
    name2exists[var_name] = existentials.size() - 1;
    if(constant) { introduced_constants++; }
    else if(sort.is_int()) { introduced_int_vars++; }
    else if(sort.is_bool()) { introduced_bool_vars++; }
    else if(sort.is_real()) { introduced_real_vars++; } 
    return F::make_lvar(UNTYPED, var_name);
  }

  F introduce_int_var() {
    std::string name = "__VAR_Z_" + std::to_string(introduced_int_vars);
    return introduce_var(name, Sort<allocator_type>(Sort<allocator_type>::Int), false);
  }

  F introduce_bool_var() {
    std::string name = "__VAR_B_" + std::to_string(introduced_bool_vars);
    return introduce_var(name, Sort<allocator_type>(Sort<allocator_type>::Bool), false);
  }

  F introduce_real_var() {
    std::string name = "__VAR_R_" + std::to_string(introduced_real_vars);
    return introduce_var(name, Sort<allocator_type>(Sort<allocator_type>::Real), false);
  }

  /** A temporary variable for the result of an integer operation: an integer if `is_using_z`, a real otherwise (the underlying domain is over floating-point numbers). */
  F introduce_arith_var() {
    return is_using_z ? introduce_int_var() : introduce_real_var();
  }

public:
  F ternarize_constant(const F& f) {
    assert(f.is(F::Z) || f.is(F::B) || f.is(F::R));
    std::string name = f.is(F::R) ? real_constant_name(f.r()) : int_constant_name(f.to_z());
    // if the constant is already a logical variable, we return it.
    SymID var_name(name);
    if (name2exists.contains(var_name) || env.contains(var_name)) {
      return F::make_lvar(UNTYPED, var_name);
    }
    auto var = introduce_var(name, f.sort().value(), true);
    conjunction.push_back(F::make_binary(var, ZEQ, f));
    return var;
  }

  /** The constant `value` in the carrier of the underlying abstract domain: an integer if `is_using_z`, the real `[value..value]` otherwise.
   * It is used for the truth values 0 and 1 of reified constraints. */
  F create_constant(int value) {
    if (is_using_z) return F::make_z(value);
    return F::make_real(value, value);
  }

private:
  /** Create a unary formula if the ternary formula can be simplified. */
  bool simplify_to_unary(F x, F y, Sig sig, F z) {
    /** Unary constraint of the form `1 <=> x <= 5`, `0 <=> x <= 5` or `1 <=> x == 5`   */
    if(is_constant_var(x) && (is_constant_var(y) || is_constant_var(z)) &&
      (sig == ZLEQ || (sig == ZEQ && constant_equals(x, 1))))
    {
      auto yv = is_constant_var(y) ? constant_of(y) : y;
      auto zv = is_constant_var(z) ? constant_of(z) : z;
      if(constant_equals(x, 0)) {
        conjunction.push_back(F::make_binary(yv, ZGT, zv));
      }
    }
    return false;
  }

  /** Create the ternary formula `x = y <sig> z`. */
  F push_ternary(F x, F y, Sig sig, F z) {
    if(simplify_to_unary(x,y,sig,z)) {
      return x;
    }
    if(sig == ZSUB) {
      /** We simplify x = y - z into y = x + z. */
      conjunction.push_back(F::make_binary(y, ZEQ, F::make_binary(x, ZADD, z)));
      return x;
    }
    /** If the simplification was not possible, we add the ternary constraint. */
    conjunction.push_back(F::make_binary(x, ZEQ, F::make_binary(y, sig, z)));
    return x;
  }

  F ternarize_unary(const F& f, bool toplevel = false) {
    F x = ternarize(f.seq(0));
    switch(f.sig()) {
      /** -x ~~> t = 0 - x */
      case ZNEG: {
        F t = push_ternary(introduce_arith_var(), ternarize(create_constant(0)), ZSUB, x);
        if(toplevel) {
          return ternarize(F::make_binary(t, ZNEQ, create_constant(0)), true);
        }
        return t;
      }
      /** |x| ~~> t1 = 0 - x /\ t2 = max(x, t1) /\ t2 >= 0 */
      case ZABS: {
        F t1 = ternarize(F::make_unary(ZNEG, x));
        F t2 = introduce_arith_var();
        compute(F::make_binary(t2, ZEQ, F::make_binary(x, ZMAX, t1)));
        compute(F::make_binary(t2, ZGEQ, create_constant(0)));
        if(toplevel) {
          return ternarize(F::make_binary(t2, ZNEQ, create_constant(0)), true);
        }
        return t2;
      }
      /** NOT x ~~> ternarize(x = 0) ~~> t = (x = 0) */
      case NOT: {
        /** At toplevel, `not x` holds when `x = 0` (for a Boolean in {0,1} as for an integer, which is true when different from 0). */
        if(toplevel) {
          compute(F::make_binary(x, ZEQ, create_constant(0)));
          return x;
        }
        return ternarize(F::make_binary(x, ZEQ, create_constant(0)));
      }
      /** In the ternary form, Booleans are integers in {0,1}, hence `bool2int(x)` is `x`. */
      case BOOL2INT: {
        /** At toplevel, `bool2int(x)` holds when `x = 1`. */
        if(toplevel) {
          compute(F::make_binary(x, ZEQ, create_constant(1)));
        }
        return x;
      }
      /** int2bool(x) ~~> ternarize(x != 0) */
      case INT2BOOL: return ternarize(F::make_binary(x, ZNEQ, create_constant(0)), toplevel);
      case MINIMIZE:
      case MAXIMIZE: {
        conjunction.push_back(F::make_unary(f.sig(), x));
        return x;
      }
      default: {
        printf("%% Detected during ternarization (during preprocessing): Unary operator %s not supported\n", string_of_sig(f.sig()));
        printf("%% In formula: "); f.print(); printf("\n");
        exit(EXIT_FAILURE);
      }
    }
  }

  /** `true` if the variable `f` has the sort `tag`. */
  bool is_sort(const F& f, typename Sort<allocator_type>::Tag tag) {
    assert(f.is(F::LV));
    auto it = name2exists.find(f.lv());
    if(it != name2exists.end()) {
      return battery::get<1>(existentials[it->second].exists()).tag == tag;
    }
    else {
      auto var_opt = env.variable_of(f.lv());
      if(var_opt.has_value()) {
        return var_opt->get().sort.tag == tag;
      }
    }
    assert(false); // undeclared variable.
    return false;
  }

  bool is_boolean(const F& f) { return is_sort(f, Sort<allocator_type>::Bool); }

  F booleanize(const F& t, Sig sig) {
    if(is_logical(sig) && !is_boolean(t)) {
      return ternarize(F::make_binary(t, ZNEQ, create_constant(0)));
    }
    return t;
  }

  F ternarize_binary(F f, bool toplevel) {
    if(f.sig() == IN && f.is_binary() && f.seq(0).is_variable() && f.seq(1).is(F::S)) {
      if(toplevel) {
        compute(decompose_in_constraint(f));
        /** The decomposition of x in S does not capture the approximation x >= min(S) /\ x <= max(S).
         * Therefore, we still give this unary constraint to the interval store in order to over-approximate it.
         * We avoid adding the over-approximation if the decomposition is also a unary constraint. */
        if(f.seq(1).s().size() > 1) {
          conjunction.push_back(f);
        }
        return F::make_true(); /* unused anyways. */
      }
      else {
        return ternarize(decompose_in_constraint(f), toplevel);
      }
    }
    /** We introduce a new temporary variable `t0`.
     * The type of `t0` is decided by the return type of the operator and whether we are at toplevel or not.
     */
    F t0;
    F t1;
    F t2;
    bool almost_ternary = false;
    /** We first handle "almost ternarized" constraint.
     * If the symbol is already an equality with a variable on one side, we only need to ternarize the other half.
     * We set t0 to be the variable and proceeds. */
    if((((f.seq(0).is_variable() || f.seq(0).is_constant()) && f.seq(1).is_binary())
     ||((f.seq(1).is_variable() || f.seq(1).is_constant()) && f.seq(0).is_binary()))
     && (f.sig() == EQUIV || f.sig() == ZEQ))
    {
      int left = f.seq(0).is_binary();
      int right = f.seq(1).is_binary();
      /** If a IN constraint appears on the right side, we decompose it here and immediately call ternarize again. */
      if(f.seq(right).sig() == IN) {
        return ternarize(F::make_binary(f.seq(left), f.sig(), decompose_in_constraint(f.seq(right))), toplevel);
      }
      t0 = ternarize(f.seq(left));
      f = f.seq(right);
      toplevel = false;
      almost_ternary = true;
    }

    t1 = ternarize(f.seq(0));
    t1 = booleanize(t1, f.sig());
    t2 = ternarize(f.seq(1));
    t2 = booleanize(t2, f.sig());
    if(!almost_ternary) {
    /** We don't need to create t0 for these formulas at toplevel. */
      if(toplevel && (f.sig() == ZNEQ || f.sig() == XOR || f.sig() == IMPLY || f.sig() == ZGT || f.sig() == ZLT)) {}
      else if(toplevel) {
        t0 = ternarize_constant(create_constant(1));
      }
      /** Over integers, the result of a logical connective or predicate is a Boolean, the result of a real operation is a real and the result of the other operations is an integer.
       * Over floating-point numbers (`!is_using_z`), every temporary variable is a real. */
      else if(is_using_z && (is_logical(f.sig()) || is_predicate(f.sig())
        || ((f.sig() == ZMIN || f.sig() == ZMAX) && is_boolean(t1) && is_boolean(t2))))
      {
        t0 = introduce_bool_var();
      }
      else if(is_using_z && !is_r_arith(f.sig())) {
        t0 = introduce_int_var();
      }
      else {
        t0 = introduce_real_var();
      }
    }
    switch(f.sig()) {
      case AND:
      case ZMIN: return push_ternary(t0, t1, ZMIN, t2);
      case OR:
      case ZMAX: return push_ternary(t0, t1, ZMAX, t2);
      case ZEQ:
      case EQUIV: return push_ternary(t0, t1, ZEQ, t2);
      // x xor y ~~> t1 = not t2 /\ t1 = (x = y)
      case ZNEQ:
      case XOR: {
        if(toplevel) {
          return push_ternary(ternarize_constant(create_constant(0)), t1, ZEQ, t2);
        }
        push_ternary(ternarize(F::make_unary(NOT, t0)), t1, ZEQ, t2);
        return t0;
      }
      case IMPLY: return ternarize(F::make_binary(F::make_unary(NOT, t1), OR, t2), toplevel);
      case ZLEQ: return push_ternary(t0, t1, ZLEQ, t2);
      // x >= y ~~> y <= x
      case ZGEQ: return push_ternary(t0, t2, ZLEQ, t1);
      // x > y ~~> !(x <= y)
      case ZGT: {
        if(toplevel) {
          return push_ternary(ternarize_constant(create_constant(0)), t1, ZLEQ, t2);
        }
        push_ternary(ternarize(F::make_unary(NOT, t0)), t1, ZLEQ, t2);
        return t0;
      }
      // x < y ~~> y > x ~~> !(y <= x)
      case ZLT: {
        if(toplevel) {
          return push_ternary(ternarize_constant(create_constant(0)), t2, ZLEQ, t1);
        }
        push_ternary(ternarize(F::make_unary(NOT, t0)), t2, ZLEQ, t1);
        return t0;
      }
      // x mod y ~~> x - y * (x div y)
      case ZTMOD:
      case ZEMOD:
      case ZFMOD:
      case ZCMOD: {
        Sig div_sig = corresponding_z_division(f.sig());
        return push_ternary(t1, t0, ZADD, ternarize(F::make_binary(t2, ZMUL, F::make_binary(t1, div_sig, t2)), false));
      }
      default: {
        return push_ternary(t0, t1, f.sig(), t2);
      }
    }
  }

  std::pair<F, F> binarize_middle(const F& f) {
    assert(f.is(F::Seq) && f.seq().size() > 2);
    battery::vector<F, allocator_type> left;
    battery::vector<F, allocator_type> right;
    int i;
    for(i = 0; i < f.seq().size() / 2; ++i) {
      left.push_back(f.seq(i));
    }
    for(; i < f.seq().size(); ++i) {
      right.push_back(f.seq(i));
    }
    return {
      ternarize(left.size() == 1 ? left.back() : F::make_nary(f.sig(), std::move(left))),
      ternarize(right.size() == 1 ? right.back() : F::make_nary(f.sig(), std::move(right)))};
  }

  F ternarize_nary(const F& f, bool toplevel) {
    if(is_associative(f.sig())) {
      auto [t1, t2] = binarize_middle(f);
      return ternarize(F::make_binary(t1, f.sig(), t2), toplevel);
    }
    else {
      F tmp = ternarize(F::make_binary(f.seq(0), f.sig(), f.seq(1)));
      for (int i = 2; i < f.seq().size() - 1; i++) {
        tmp = ternarize(F::make_binary(tmp, f.sig(), f.seq(i)));
      }
      tmp = ternarize(F::make_binary(tmp, f.sig(), f.seq(f.seq().size() - 1)), toplevel);
      return tmp;
    }
  }

  F ternarize(const F& f, bool toplevel = false) {
    if (f.is_variable()) {
      if(toplevel) {
        /** A Boolean variable is in {0,1}, hence it holds when `f = 1`. */
        if(is_boolean(f)) {
          compute(F::make_binary(f, ZEQ, create_constant(1)));
          return f;
        }
        /** An integer variable holds when it is different from 0. */
        return ternarize(F::make_binary(f, ZNEQ, create_constant(0)), true);
      }
      return f;
    }
    else if (f.is(F::Z) || f.is(F::B)) {
      if(toplevel) {
        return f.to_z() != 0 ? F::make_true() : F::make_false();
      }
      return ternarize_constant(f);
    }
    else if (f.is(F::S)) {
      return f;
    }
    else if (f.is(F::R)) {
      if(toplevel) {
        /** As for integers, a real constant is true when it is different from 0, which is certain only if 0 is not in its approximation. */
        const auto& r = f.r();
        return battery::get<0>(r) > 0.0 || battery::get<1>(r) < 0.0 ? F::make_true() : F::make_false();
      }
      return ternarize_constant(f);
    }
    else if (f.is_unary()) {
      return ternarize_unary(f, toplevel);
    }
    else if (f.is_binary()) {
      return ternarize_binary(f, toplevel);
    }
    else if (f.is(F::Seq) && f.seq().size() > 2) {
      return ternarize_nary(f, toplevel);
    }
    printf("%% Detected during ternarization (during preprocessing): unsupported formula.");
    f.print();
    printf("\n");
    exit(EXIT_FAILURE);
  }

public:
  void compute(const F& f) {
    if (f.is(F::Seq) && f.sig() == AND) {
      const auto& seq = f.seq();
      for (int i = 0; i < seq.size(); ++i) {
        compute(f.seq(i));
      }
    }
    else if(f.is(F::E)) {
      existentials.push_back(f);
      SymID var_name = battery::get<0>(f.exists());
      name2exists[var_name] = existentials.size() - 1;
      /** If ternarize has been called before, some temporary variables __VAR_Z_* and __VAR_B_* might already have been created.
       * In that case, we need to update the counters to avoid conflicts.
       * This is not perfect, because it requires existential quantifier to be in the beginning of the formula (before we introduce any variable).
       * For more robustness, we should rename the variables in the formula, if introduced_int_vars >= X in __VAR_Z_X.
       */
      introduce_existing_var(var_name.str());
    }
    else if(!f.is(F::ESeq) && !is_extended_ternary_form(f)) {
      ternarize(f, true);
    }
    // Either it is unary, an extended formula or already in ternary form.
    else {
      conjunction.push_back(f);
    }
  }

  F create() && {
    auto ternarized_formula = std::move(existentials);
    for (int i = 0; i < conjunction.size(); ++i) {
      ternarized_formula.push_back(std::move(conjunction[i]));
    }
    if(ternarized_formula.size() == 1) {
      return std::move(ternarized_formula[0]);
    }
    return F::make_nary(AND, std::move(ternarized_formula), UNTYPED, false);
  }
};

} // namespace impl

/**
 * Given a formula `f`, we transform it into a conjunction of formulas of this form:
 * 1. `x <op> c` where `c` is a constant.
 * 2. `x = (y <op> z)` where `<op>` is a binary integer operator, either arithmetic or a comparison (`ZEQ`, `ZLEQ`).
 * This ternary form is used by the lala-pc/PIR solver.
 * In this form, Booleans are integers in {0,1}: `BOOL2INT` is erased and `INT2BOOL(x)` becomes `x != 0`.
 */
template <class F, class Env = VarEnv<battery::standard_allocator>>
F ternarize(const F& f, const Env& env = Env(), const bool is_using_z = true, const std::vector<int>& constants = {}) {
  impl::Ternarizer<F, Env> ternarizer(env, is_using_z);
  for(int c : constants) {
    ternarizer.ternarize_constant(ternarizer.create_constant(c));
  }
  ternarizer.compute(f);
  return std::move(ternarizer).create();
}

} // namespace lala

#endif // LALA_CORE_TERNARIZE_HPP