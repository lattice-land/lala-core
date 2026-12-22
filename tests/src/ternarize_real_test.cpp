// Ternarization of formulas over real numbers, and over integers when the underlying domain is over floating-point numbers (`is_using_z = false`).

#include <gtest/gtest.h>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;
using S = Sort<standard_allocator>;

namespace {
  F var(const char* name) { return F::make_lvar(UNTYPED, SymID(name)); }
  F exists(const char* name, S::Tag tag) { return F::make_exists(UNTYPED, SymID(name), S(tag)); }
  F real(double r) { return F::make_real(r, r); }

  /** The interval of the decimal literal `s` with outward rounding, as computed by the FlatZinc parser (`string_to_real` in lala-parsing):
   * `s` rounded toward -inf and toward +inf, hence two consecutive doubles when `s` is not representable. */
  logic_real parse_real(const char* s) {
    int old = std::fegetround();
    std::fesetround(FE_DOWNWARD);
    double lb = std::strtod(s, nullptr);
    std::fesetround(FE_UPWARD);
    double ub = std::strtod(s, nullptr);
    std::fesetround(old);
    return battery::make_tuple(lb, ub);
  }

  /** `var x:R, var y:R, var i:Z, var j:Z` followed by the constraints `cs`. */
  F model(std::initializer_list<F> cs) {
    F::Sequence seq;
    seq.push_back(exists("x", S::Real));
    seq.push_back(exists("y", S::Real));
    seq.push_back(exists("i", S::Int));
    seq.push_back(exists("j", S::Int));
    for(const F& c : cs) { seq.push_back(c); }
    return F::make_nary(AND, std::move(seq));
  }

  const F::Sequence& conjuncts(const F& t) {
    EXPECT_TRUE(t.is(F::Seq) && t.sig() == AND);
    return t.seq();
  }

  /** The sort of the variable `name` declared in the ternarized formula `t`. */
  S::Tag sort_of(const F& t, const std::string& name) {
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      const F& c = cs[k];
      if(c.is(F::E) && battery::get<0>(c.exists()).str() == name) {
        return battery::get<1>(c.exists()).tag;
      }
    }
    ADD_FAILURE() << "variable " << name << " is not declared.";
    return S::Set;
  }

  /** The variable `x` of the ternary constraint `x = (y <sig> z)` in `t`. */
  std::string result_of(const F& t, Sig sig) {
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      const F& c = cs[k];
      if(c.is_binary() && c.sig() == ZEQ && c.seq(0).is(F::LV) && c.seq(1).is_binary() && c.seq(1).sig() == sig) {
        return c.seq(0).lv().str();
      }
    }
    ADD_FAILURE() << "no ternary constraint with the operator " << string_of_sig(sig);
    return "";
  }

  int count_binary(const F& t, Sig sig) {
    int n = 0;
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      const F& c = cs[k];
      if(c.is_binary() && c.sig() == sig) { ++n; }
    }
    return n;
  }
}

/** The readable part of the name of a decimal literal parsed with outward rounding is this literal (normalized), and it lies in the interval. */
TEST(TernarizeRealTest, RealConstantNamesShowTheLiteral) {
  const std::pair<const char*, const char*> literals[] = {
    {"0.1", "0.1"}, {"3.14159", "3.14159"}, {"123456.789", "123456.789"}, {"0.000123", "0.000123"},
    {"0.333333333333333", "0.333333333333333"}, {"2.5e-7", "2.5em07"}, {"6.02214076e23", "6.02214076e23"},
    {"1e300", "1e300"}, {"1e-300", "1em300"}, {"-42.125", "m42.125"}, {"100", "100"}, {"0.0", "0"}};
  for(auto [literal, readable] : literals) {
    logic_real r = parse_real(literal);
    std::string name = real_constant_name(r);
    std::string expected = real_constant_prefix + readable + "_";
    EXPECT_TRUE(name.starts_with(expected)) << literal << " is named " << name;
    /** The readable value (with `m` replaced by `-`) is in `[lb..ub]`: rounding it down (resp. up) does not go below `lb` (resp. above `ub`). */
    std::string value = readable;
    for(char& c : value) { if(c == 'm') { c = '-'; } }
    logic_real v = parse_real(value.c_str());
    EXPECT_GE(battery::get<0>(v), battery::get<0>(r)) << literal;
    EXPECT_LE(battery::get<1>(v), battery::get<1>(r)) << literal;
  }
}

TEST(TernarizeRealTest, RealConstantNamesAreExact) {
  const double values[] = {0.0, -0.0, 1.0, 2.5, -3.75, 0.1, 1e-9, 2e-9, 1e300, -1e-300,
    std::nextafter(1.0, 2.0), INFINITY, -INFINITY};
  for(double lb : values) {
    for(double ub : values) {
      F c = F::make_lvar(UNTYPED, SymID(real_constant_name(battery::make_tuple(lb, ub))));
      EXPECT_TRUE(is_constant_var(c));
      EXPECT_TRUE(is_real_constant_var(c));
      EXPECT_FALSE(is_int_constant_var(c));
      logic_real r = value_of_real_constant(c);
      EXPECT_EQ(std::bit_cast<uint64_t>(battery::get<0>(r)), std::bit_cast<uint64_t>(lb));
      EXPECT_EQ(std::bit_cast<uint64_t>(battery::get<1>(r)), std::bit_cast<uint64_t>(ub));
    }
  }
  /** The name starts with a readable value, followed by the exact bit patterns. */
  EXPECT_EQ(real_constant_name(battery::make_tuple(2.5, 2.5)), "__CONSTANT_R_2.5_4004000000000000_4004000000000000");
  EXPECT_EQ(real_constant_name(battery::make_tuple(1.0, 1.0)), "__CONSTANT_R_1_3ff0000000000000_3ff0000000000000");
  EXPECT_EQ(real_constant_name(battery::make_tuple(-3.75, -3.75)), "__CONSTANT_R_m3.75_c00e000000000000_c00e000000000000");
  /** 0.1 and 1e-9 are not representable: they are approximated by the two consecutive doubles around them. */
  logic_real r01 = parse_real("0.1");
  EXPECT_LT(battery::get<0>(r01), battery::get<1>(r01));
  EXPECT_EQ(std::nextafter(battery::get<0>(r01), INFINITY), battery::get<1>(r01));
  /** The readable part is the real number itself, the bits are the floating-point bounds. */
  EXPECT_EQ(real_constant_name(r01), "__CONSTANT_R_0.1_3fb9999999999999_3fb999999999999a");
  EXPECT_EQ(real_constant_name(parse_real("-0.1")), "__CONSTANT_R_m0.1_bfb999999999999a_bfb9999999999999");
  EXPECT_EQ(real_constant_name(parse_real("1e-9")), "__CONSTANT_R_1em09_3e112e0be826d694_3e112e0be826d695");
  /** 2.5 is representable, hence a singleton. */
  EXPECT_EQ(real_constant_name(parse_real("2.5")), "__CONSTANT_R_2.5_4004000000000000_4004000000000000");
  /** The singleton of the double nearest to 0.1 is not 0.1, its readable part is the exact value of this double. */
  EXPECT_EQ(real_constant_name(battery::make_tuple(0.1, 0.1)), "__CONSTANT_R_0.1000000000000000055511151231257827021181583404541015625_3fb999999999999a_3fb999999999999a");
  EXPECT_EQ(real_constant_name(battery::make_tuple(-0.0, 0.0)), "__CONSTANT_R_0_8000000000000000_0000000000000000");
  /** A larger interval does not approximate a single real number: both bounds are shown. */
  EXPECT_EQ(real_constant_name(battery::make_tuple(-1.0, 2.0)), "__CONSTANT_R_m1_2_bff0000000000000_4000000000000000");
  EXPECT_EQ(real_constant_name(battery::make_tuple(-INFINITY, INFINITY)), "__CONSTANT_R_minf_inf_fff0000000000000_7ff0000000000000");
  /** Values printed identically with `%f` must not share a name. */
  EXPECT_NE(real_constant_name(parse_real("1e-9")), real_constant_name(parse_real("2e-9")));
  /** A real constant is never decoded as an integer one, and conversely. */
  F one_z = F::make_lvar(UNTYPED, SymID(int_constant_name(1)));
  F m5_z = F::make_lvar(UNTYPED, SymID(int_constant_name(-5)));
  F one_r = F::make_lvar(UNTYPED, SymID(real_constant_name(battery::make_tuple(1.0, 1.0))));
  EXPECT_EQ(value_of_constant(one_z), 1);
  EXPECT_EQ(value_of_constant(m5_z), -5);
  EXPECT_TRUE(constant_equals(one_z, 1));
  EXPECT_TRUE(constant_equals(one_r, 1));
  EXPECT_FALSE(constant_equals(one_r, 0));
  EXPECT_EQ(constant_of(one_r), real(1.0));
  EXPECT_EQ(constant_of(m5_z), F::make_z(-5));
}

/** Regression: the truth constant `1.0` used to be decoded as `0` (its introduction index), which added the negation `__VAR_R_0 > 5` of `i + j <= 5`. */
TEST(TernarizeRealTest, TruthConstantIsDecodedByValue) {
  F t = ternarize(model({
    F::make_binary(var("x"), RLEQ, var("y")),
    F::make_binary(F::make_binary(var("i"), ZADD, var("j")), ZLEQ, F::make_z(5))}),
    VarEnv<standard_allocator>(), false);
  EXPECT_EQ(count_binary(t, ZGT), 0);
}

/** `i > 3` is `0 = (i <= 3)`, which is simplified into the unary constraint `i > 3` with the real truth constant 0. */
TEST(TernarizeRealTest, SimplifyToUnaryWithRealTruthConstant) {
  F t = ternarize(model({F::make_binary(var("i"), ZGT, F::make_z(3))}), VarEnv<standard_allocator>(), false);
  EXPECT_EQ(count_binary(t, ZGT), 1);
}

/** Regression: over integers, the result of a real operation used to be stored in an integer variable. */
TEST(TernarizeRealTest, RealOperationHasRealTemporaryOverIntegers) {
  F t = ternarize(model({F::make_binary(F::make_binary(var("x"), RADD, var("y")), RLEQ, real(2.5))}));
  EXPECT_EQ(sort_of(t, result_of(t, RADD)), S::Real);
}

TEST(TernarizeRealTest, IntegerOperationHasIntTemporaryOverIntegers) {
  F t = ternarize(model({F::make_binary(F::make_binary(var("i"), ZADD, var("j")), ZLEQ, F::make_z(5))}));
  EXPECT_EQ(sort_of(t, result_of(t, ZADD)), S::Int);
}

/** Over integers, nested predicates and connectives produce Boolean temporaries.
 * Over floating-point numbers, every temporary (and truth constant) is a real. */
TEST(TernarizeRealTest, TemporariesOfConnectives) {
  F f = F::make_binary(var("i"), ZEQ,
    F::make_unary(BOOL2INT, F::make_binary(
      F::make_binary(var("x"), RLEQ, var("y")), AND, F::make_binary(var("y"), RLEQ, real(3.0)))));
  F tz = ternarize(model({f}), VarEnv<standard_allocator>(), true);
  EXPECT_EQ(sort_of(tz, result_of(tz, ZMIN)), S::Bool);
  EXPECT_EQ(sort_of(tz, result_of(tz, RLEQ)), S::Bool);

  F tr = ternarize(model({f}), VarEnv<standard_allocator>(), false);
  EXPECT_EQ(sort_of(tr, result_of(tr, ZMIN)), S::Real);
  EXPECT_EQ(sort_of(tr, result_of(tr, RLEQ)), S::Real);
}

namespace {
  /** The ternary constraint `x = (y <sig> z)` of `t`, which must be unique. */
  const F& ternary_of(const F& t, Sig sig) {
    static const F none = F::make_false();
    const F* found = &none;
    int n = 0;
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      const F& c = cs[k];
      if(c.is_binary() && c.sig() == ZEQ && c.seq(1).is_binary() && c.seq(1).sig() == sig) {
        found = &c;
        ++n;
      }
    }
    EXPECT_EQ(n, 1) << "expected a single ternary constraint with the operator " << string_of_sig(sig);
    return *found;
  }

  std::string name_of(const F& v) { return v.lv().str(); }

  int count_declared(const F& t, const std::string& prefix) {
    int n = 0;
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      if(cs[k].is(F::E) && battery::get<0>(cs[k].exists()).str().starts_with(prefix)) { ++n; }
    }
    return n;
  }

  const std::string real_zero_name = real_constant_name(battery::make_tuple(0.0, 0.0));

  /** The results `x` of the ternary constraints `x = (y <sig> z)` of `t`. */
  std::vector<std::string> results_of(const F& t, Sig sig) {
    std::vector<std::string> res;
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      const F& c = cs[k];
      if(c.is_binary() && c.sig() == ZEQ && c.seq(0).is(F::LV) && c.seq(1).is_binary() && c.seq(1).sig() == sig) {
        res.push_back(name_of(c.seq(0)));
      }
    }
    return res;
  }

  bool contains(const std::vector<std::string>& names, const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  }

  /** `w0 * v0 + w1 * v1 + w2 * v2` as produced by the FlatZinc parser for a linear constraint. */
  F linear_sum(Sig add, Sig mul, F w0, const char* v0, F w1, const char* v1, F w2, const char* v2) {
    F::Sequence sum;
    sum.push_back(F::make_binary(w0, mul, var(v0)));
    sum.push_back(F::make_binary(w1, mul, var(v1)));
    sum.push_back(F::make_binary(w2, mul, var(v2)));
    return F::make_nary(add, std::move(sum));
  }
}

/** `y = -.x` ~~> `0 = (t +. x)`, `t` real, whatever the underlying domain. Used to exit with "Unary operator -. not supported". */
TEST(TernarizeRealTest, RealNegation) {
  for(bool is_using_z : {true, false}) {
    F t = ternarize(model({F::make_binary(var("y"), REQ, F::make_unary(RNEG, var("x")))}), VarEnv<standard_allocator>(), is_using_z);
    const F& c = ternary_of(t, RADD);
    EXPECT_EQ(name_of(c.seq(0)), real_zero_name) << "is_using_z=" << is_using_z;
    EXPECT_EQ(name_of(c.seq(1).seq(1)), "x");
    std::string neg = name_of(c.seq(1).seq(0));
    EXPECT_EQ(sort_of(t, neg), S::Real) << "is_using_z=" << is_using_z;
    EXPECT_EQ(count_binary(t, RSUB), 0);
  }
}

/** `y = abs(x)` ~~> `0 = (t1 +. x) /\ t2 = max(x, t1) /\ t2 >=. 0`, `t1` and `t2` real. */
TEST(TernarizeRealTest, RealAbsoluteValue) {
  for(bool is_using_z : {true, false}) {
    F t = ternarize(model({F::make_binary(var("y"), REQ, F::make_unary(RABS, var("x")))}), VarEnv<standard_allocator>(), is_using_z);
    const F& neg = ternary_of(t, RADD);
    const F& max = ternary_of(t, RMAX);
    std::string t1 = name_of(neg.seq(1).seq(0));
    std::string t2 = name_of(max.seq(0));
    EXPECT_EQ(name_of(max.seq(1).seq(0)), "x");
    EXPECT_EQ(name_of(max.seq(1).seq(1)), t1);
    EXPECT_EQ(sort_of(t, t1), S::Real) << "is_using_z=" << is_using_z;
    EXPECT_EQ(sort_of(t, t2), S::Real) << "is_using_z=" << is_using_z;
    /** The unary constraint `t2 >=. 0`. */
    bool nonneg = false;
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      const F& c = cs[k];
      if(c.is_binary() && c.sig() == RGEQ && c.seq(0).is(F::LV) && name_of(c.seq(0)) == t2 && c.seq(1) == real(0.0)) {
        nonneg = true;
      }
    }
    EXPECT_TRUE(nonneg) << "is_using_z=" << is_using_z;
  }
}

/** `x = int2real(i)` is `x = i`: no temporary variable. */
TEST(TernarizeRealTest, IntToRealIsErased) {
  for(bool is_using_z : {true, false}) {
    F t = ternarize(model({F::make_binary(var("x"), REQ, F::make_unary(INT2REAL, var("i")))}), VarEnv<standard_allocator>(), is_using_z);
    EXPECT_EQ(count_declared(t, "__VAR_"), 0) << "is_using_z=" << is_using_z;
    const F& c = ternary_of(t, REQ);
    EXPECT_EQ(name_of(c.seq(1).seq(0)), "x");
    EXPECT_EQ(name_of(c.seq(1).seq(1)), "i");
  }
}

/** Real negation and absolute value nested in a constraint, and at toplevel, where they hold when different from 0. */
TEST(TernarizeRealTest, RealUnaryNestedAndToplevel) {
  F t = ternarize(model({
    F::make_binary(F::make_binary(F::make_unary(RABS, var("x")), RADD, F::make_unary(RNEG, var("y"))), RLEQ, real(1.0)),
    F::make_unary(RNEG, var("x")),
    F::make_unary(RABS, var("y"))}),
    VarEnv<standard_allocator>(), false);
  EXPECT_EQ(count_binary(t, RSUB), 0);
  EXPECT_EQ(count_declared(t, int_constant_prefix), 0);
}

/** `(x +. x) =. y` (as `float_plus`) is `y = (x +. x)`: no temporary variable and no equality constraint.
 * It used to be `t = (x +. x) /\ 1 = (t =. y)` because only `ZEQ` and `EQUIV` were recognized. */
TEST(TernarizeRealTest, RealEquationDefinesItsVariable) {
  for(bool is_using_z : {true, false}) {
    F t = ternarize(model({F::make_binary(F::make_binary(var("x"), RADD, var("x")), REQ, var("y"))}), VarEnv<standard_allocator>(), is_using_z);
    EXPECT_EQ(count_declared(t, "__VAR_"), 0) << "is_using_z=" << is_using_z;
    EXPECT_EQ(results_of(t, RADD), std::vector<std::string>{"y"}) << "is_using_z=" << is_using_z;
    EXPECT_TRUE(results_of(t, REQ).empty()) << "is_using_z=" << is_using_z;
  }
  /** With a constant on the other side: `2.5 =. x *. y` is `2.5 = (x *. y)`. */
  F t = ternarize(model({F::make_binary(real(2.5), REQ, F::make_binary(var("x"), RMUL, var("y")))}), VarEnv<standard_allocator>(), false);
  EXPECT_EQ(count_declared(t, "__VAR_"), 0);
  EXPECT_EQ(results_of(t, RMUL), std::vector<std::string>{real_constant_name(battery::make_tuple(2.5, 2.5))});
}

/** `2x +. 3y +. 4x =. 1.5` (as `float_lin_eq`): the constant 1.5 is the result of the last addition.
 * It used to have one more temporary variable `t` and the constraint `1 = (t =. 1.5)`. */
TEST(TernarizeRealTest, RealLinearEquation) {
  logic_real c = parse_real("1.5");
  F f = F::make_binary(linear_sum(RADD, RMUL, real(2.0), "x", real(3.0), "y", real(4.0), "x"), REQ, F::make_real(battery::get<0>(c), battery::get<1>(c)));
  for(bool is_using_z : {true, false}) {
    F t = ternarize(model({f}), VarEnv<standard_allocator>(), is_using_z);
    EXPECT_EQ(count_declared(t, "__VAR_"), 4) << "is_using_z=" << is_using_z; // 3 products and 1 addition.
    std::vector<std::string> sums = results_of(t, RADD);
    EXPECT_EQ(sums.size(), 2);
    EXPECT_TRUE(contains(sums, real_constant_name(c))) << "is_using_z=" << is_using_z;
    EXPECT_TRUE(results_of(t, REQ).empty()) << "is_using_z=" << is_using_z;
  }
}

/** Same over integers: `2i + 3j + 4i = 5` (as `int_lin_eq`), the constant 5 is the result of the last addition. */
TEST(TernarizeRealTest, IntegerLinearEquation) {
  F f = F::make_binary(linear_sum(ZADD, ZMUL, F::make_z(2), "i", F::make_z(3), "j", F::make_z(4), "i"), ZEQ, F::make_z(5));
  F t = ternarize(model({f}), VarEnv<standard_allocator>(), true);
  EXPECT_EQ(count_declared(t, "__VAR_"), 4);
  std::vector<std::string> sums = results_of(t, ZADD);
  EXPECT_EQ(sums.size(), 2);
  EXPECT_TRUE(contains(sums, int_constant_name(5)));
  EXPECT_TRUE(results_of(t, ZEQ).empty());
}

/** `b <=> (p /\ q /\ r)`: `b` is the result of the last conjunction (`min`), without an equivalence constraint. */
TEST(TernarizeRealTest, ReifiedNaryConjunction) {
  F::Sequence seq;
  for(const char* v : {"b", "p", "q", "r"}) { seq.push_back(exists(v, S::Bool)); }
  F::Sequence conj;
  for(const char* v : {"p", "q", "r"}) { conj.push_back(var(v)); }
  seq.push_back(F::make_binary(var("b"), EQUIV, F::make_nary(AND, std::move(conj))));
  F t = ternarize(F::make_nary(AND, std::move(seq)), VarEnv<standard_allocator>(), true);
  EXPECT_EQ(count_declared(t, "__VAR_"), 1); // `q /\ r`.
  EXPECT_TRUE(contains(results_of(t, ZMIN), "b"));
  EXPECT_TRUE(results_of(t, ZEQ).empty());
}

/** Unchanged: an equality between two function applications, or with a unary function, still needs an equality constraint. */
TEST(TernarizeRealTest, EquationsThatAreNotAlmostTernary) {
  F t = ternarize(model({F::make_binary(F::make_binary(var("x"), RADD, var("y")), REQ, F::make_binary(var("x"), RMUL, var("y")))}), VarEnv<standard_allocator>(), false);
  EXPECT_EQ(results_of(t, REQ).size(), 1);
  EXPECT_EQ(count_declared(t, "__VAR_"), 2);
  F u = ternarize(model({F::make_binary(var("y"), REQ, F::make_unary(RNEG, var("x")))}), VarEnv<standard_allocator>(), false);
  EXPECT_EQ(results_of(u, REQ).size(), 1);
}

/** Over floating-point numbers, the truth constants are reals, never integers. */
TEST(TernarizeRealTest, NoIntegerTruthConstantOverFloats) {
  F t = ternarize(model({
    F::make_binary(var("x"), RLEQ, var("y")),
    F::make_binary(var("i"), ZNEQ, var("j")),
    F::make_binary(var("i"), ZLT, var("j")),
    F::make_unary(NOT, F::make_binary(var("x"), RLEQ, real(1.0)))}),
    VarEnv<standard_allocator>(), false);
  const auto& cs = conjuncts(t);
  for(int k = 0; k < cs.size(); ++k) {
    const F& c = cs[k];
    if(c.is(F::E)) {
      std::string name = battery::get<0>(c.exists()).str();
      EXPECT_FALSE(name.starts_with(int_constant_prefix)) << name;
    }
  }
}

namespace {
  struct Comparison {
    Sig sig;       // The comparison `x <sig> y`.
    Sig op;        // The comparison of its ternary form `c = (u <op> v)`.
    bool swapped;  // `(u, v)` is `(y, x)` instead of `(x, y)`.
    int truth;     // The constant `c` at toplevel.
  };

  /** Each comparison is rewritten with `=` or `<=` of its own family (`=.` and `<=.` for the real ones). */
  const Comparison comparisons[] = {
    {ZLEQ, ZLEQ, false, 1}, {ZGEQ, ZLEQ, true, 1}, {ZGT, ZLEQ, false, 0}, {ZLT, ZLEQ, true, 0}, {ZNEQ, ZEQ, false, 0},
    {RLEQ, RLEQ, false, 1}, {RGEQ, RLEQ, true, 1}, {RGT, RLEQ, false, 0}, {RLT, RLEQ, true, 0}, {RNEQ, REQ, false, 0}};

  bool is_real_comparison(Sig sig) { return sig == RLEQ || sig == RGEQ || sig == RGT || sig == RLT || sig == RNEQ || sig == REQ; }
}

/** `x <sig> y` at toplevel is `c = (u <op> v)` with the constant `c` (0 for a negated comparison), without temporary variable.
 * The real comparisons `>=.`, `>.`, `<.` and `!=.` used to be kept as they are, e.g. `1 = (x <. y)`, which the propagators do not support. */
TEST(TernarizeRealTest, ComparisonsAreRewrittenWithEqAndLeq) {
  for(bool is_using_z : {true, false}) {
    for(const Comparison& cmp : comparisons) {
      bool real = is_real_comparison(cmp.sig);
      const char* x = real ? "x" : "i";
      const char* y = real ? "y" : "j";
      F t = ternarize(model({F::make_binary(var(x), cmp.sig, var(y))}), VarEnv<standard_allocator>(), is_using_z);
      std::string where = std::string(string_of_sig(cmp.sig)) + " is_using_z=" + (is_using_z ? "1" : "0");
      EXPECT_EQ(count_declared(t, "__VAR_"), 0) << where;
      const F& c = ternary_of(t, cmp.op);
      EXPECT_TRUE(constant_equals(c.seq(0), cmp.truth)) << where << ": " << name_of(c.seq(0));
      EXPECT_EQ(name_of(c.seq(1).seq(0)), cmp.swapped ? y : x) << where;
      EXPECT_EQ(name_of(c.seq(1).seq(1)), cmp.swapped ? x : y) << where;
      /** No other ternary constraint, and a single truth constant (no `1` for a negated comparison). */
      int ternaries = 0;
      const auto& cs = conjuncts(t);
      for(int k = 0; k < cs.size(); ++k) { if(cs[k].is_binary() && cs[k].seq(1).is_binary()) { ++ternaries; } }
      EXPECT_EQ(ternaries, 1) << where;
      EXPECT_EQ(count_declared(t, int_constant_prefix) + count_declared(t, real_constant_prefix), 1) << where;
    }
  }
}

/** `b <=> x <sig> y`: `b` is the result of `b = (u <op> v)`, or, for a negated comparison, `nb = (u <op> v) /\ nb = (b = 0)`. */
TEST(TernarizeRealTest, ReifiedComparisonsAreRewrittenWithEqAndLeq) {
  for(bool is_using_z : {true, false}) {
    for(const Comparison& cmp : comparisons) {
      bool real = is_real_comparison(cmp.sig);
      const char* x = real ? "x" : "i";
      const char* y = real ? "y" : "j";
      F::Sequence seq;
      seq.push_back(exists("b", S::Bool));
      seq.push_back(exists(x, real ? S::Real : S::Int));
      seq.push_back(exists(y, real ? S::Real : S::Int));
      seq.push_back(F::make_binary(var("b"), EQUIV, F::make_binary(var(x), cmp.sig, var(y))));
      F t = ternarize(F::make_nary(AND, std::move(seq)), VarEnv<standard_allocator>(), is_using_z);
      std::string where = std::string(string_of_sig(cmp.sig)) + " is_using_z=" + (is_using_z ? "1" : "0");
      std::vector<std::string> results = results_of(t, cmp.op);
      bool negated = cmp.truth == 0;
      if(cmp.op == ZEQ) {
        /** `!=` gives two `=` constraints: `nb = (i = j)` and `nb = (b = 0)`. */
        ASSERT_EQ(results.size(), 2) << where;
        EXPECT_EQ(results[0], results[1]) << where;
      }
      else {
        ASSERT_EQ(results.size(), 1) << where;
      }
      if(!negated) {
        EXPECT_EQ(results[0], "b") << where;
        EXPECT_EQ(count_declared(t, "__VAR_"), 0) << where;
        continue;
      }
      /** The negation `nb = (b = 0)`. */
      EXPECT_NE(results[0], "b") << where;
      EXPECT_EQ(count_declared(t, "__VAR_"), 1) << where;
      bool negation = false;
      const auto& cs = conjuncts(t);
      for(int k = 0; k < cs.size(); ++k) {
        const F& n = cs[k];
        if(n.is_binary() && n.sig() == ZEQ && n.seq(1).is_binary() && n.seq(1).sig() == ZEQ
          && name_of(n.seq(0)) == results[0] && name_of(n.seq(1).seq(0)) == "b" && constant_equals(n.seq(1).seq(1), 0))
        {
          negation = true;
        }
      }
      EXPECT_TRUE(negation) << where;
    }
  }
}

namespace {
  /** The unary constraints `v <sig> k` of `t` on the variable `v`. */
  std::vector<F> bounds_of(const F& t, const std::string& v) {
    std::vector<F> res;
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) {
      const F& c = cs[k];
      if(c.is_binary() && c.seq(0).is(F::LV) && name_of(c.seq(0)) == v && (c.seq(1).is(F::Z) || c.seq(1).is(F::R))) {
        res.push_back(c);
      }
    }
    return res;
  }

  int count_constants(const F& t) {
    return count_declared(t, int_constant_prefix) + count_declared(t, real_constant_prefix);
  }

  int count_ternaries(const F& t) {
    int n = 0;
    const auto& cs = conjuncts(t);
    for(int k = 0; k < cs.size(); ++k) { if(cs[k].is_binary() && cs[k].seq(1).is_binary()) { ++n; } }
    return n;
  }

  struct Bound {
    bool real;      // Over `x, y` (real) or `i, j` (integer).
    bool number_first; // `k <sig> term` instead of `term <sig> k`.
    Sig sig;        // The order in the source.
    Sig bound;      // The order of the bound `t <bound> k`.
  };

  const Bound bounds[] = {
    {false, false, ZLEQ, ZLEQ}, {false, false, ZGEQ, ZGEQ}, {false, false, ZLT, ZLT}, {false, false, ZGT, ZGT},
    {false, true, ZLEQ, ZGEQ}, {false, true, ZGEQ, ZLEQ}, {false, true, ZLT, ZGT}, {false, true, ZGT, ZLT},
    {true, false, RLEQ, RLEQ}, {true, false, RGEQ, RGEQ}, {true, false, RLT, RLT}, {true, false, RGT, RGT},
    {true, true, RLEQ, RGEQ}, {true, true, RGEQ, RLEQ}, {true, true, RLT, RGT}, {true, true, RGT, RLT}};
}

/** At toplevel, `term <sig> k` is `t = term /\ t <sig> k`, and `k <sig> term` is `t = term /\ t <sig'> k` (`sig'` the converse of `sig`).
 * No constant is created: it used to be the ternary constraint `1 = (t <= __CONSTANT_5)` with the constants `1` and `5`.
 * The number `k` is kept as it is, in particular the interval of a real which is not representable (e.g., 0.1). */
TEST(TernarizeRealTest, OrderWithNumberIsABound) {
  logic_real r01 = parse_real("0.1");
  for(bool is_using_z : {true, false}) {
    for(const Bound& b : bounds) {
      const char* x = b.real ? "x" : "i";
      const char* y = b.real ? "y" : "j";
      F term = F::make_binary(var(x), b.real ? RADD : ZADD, var(y));
      F k = b.real ? F::make_real(battery::get<0>(r01), battery::get<1>(r01)) : F::make_z(5);
      F f = b.number_first ? F::make_binary(k, b.sig, term) : F::make_binary(term, b.sig, k);
      F t = ternarize(model({f}), VarEnv<standard_allocator>(), is_using_z);
      std::string where = std::string(string_of_sig(b.sig)) + (b.number_first ? " (number first)" : "") + " is_using_z=" + (is_using_z ? "1" : "0");
      EXPECT_EQ(count_constants(t), 0) << where;
      EXPECT_EQ(count_ternaries(t), 1) << where; // `t = term`.
      std::string sum = result_of(t, b.real ? RADD : ZADD);
      std::vector<F> bs = bounds_of(t, sum);
      ASSERT_EQ(bs.size(), 1) << where;
      EXPECT_EQ(bs[0].sig(), b.bound) << where;
      EXPECT_EQ(bs[0].seq(1), k) << where;
    }
  }
}

/** A comparison with a variable is unchanged, as well as `!=` which is not a bound. */
TEST(TernarizeRealTest, OrderBetweenTermsIsNotABound) {
  for(bool is_using_z : {true, false}) {
    F t = ternarize(model({
      F::make_binary(F::make_binary(var("x"), RADD, var("y")), RLEQ, var("x")),
      F::make_binary(F::make_binary(var("i"), ZADD, var("j")), ZNEQ, F::make_z(5))}),
      VarEnv<standard_allocator>(), is_using_z);
    EXPECT_EQ(results_of(t, RLEQ).size(), 1);
    const F& neq = ternary_of(t, ZEQ);
    EXPECT_TRUE(constant_equals(neq.seq(0), 0));
    EXPECT_EQ(name_of(neq.seq(1).seq(1)), int_constant_name(5));
  }
}

/** When the constant is already a variable (e.g., in a formula ternarized before), `c = (t <= k)` is simplified into a bound, with `k` replaced by its value.
 * It used to add the bound `t > k` for `0 = (t <= k)` and keep the ternary constraint, and not to simplify the other cases. */
TEST(TernarizeRealTest, SimplifyToUnaryWithConstantVariables) {
  logic_real r01 = parse_real("0.1");
  std::string k01 = real_constant_name(r01);
  std::string k5 = int_constant_name(5);
  for(bool is_using_z : {true, false}) {
    struct Case { F f; std::string bounded; Sig sig; F k; };
    F sum_z = F::make_binary(var("i"), ZADD, var("j"));
    F sum_r = F::make_binary(var("x"), RADD, var("y"));
    F c01 = F::make_real(battery::get<0>(r01), battery::get<1>(r01));
    const Case cases[] = {
      {F::make_binary(sum_z, ZLEQ, var(k5.c_str())), "i+j", ZLEQ, F::make_z(5)},  // 1 = (t <= k)
      {F::make_binary(sum_z, ZGT, var(k5.c_str())), "i+j", ZGT, F::make_z(5)},    // 0 = (t <= k)
      {F::make_binary(var(k5.c_str()), ZLT, sum_z), "i+j", ZGT, F::make_z(5)},    // 0 = (t <= k), `k` first
      {F::make_binary(sum_r, RGEQ, var(k01.c_str())), "x+y", RGEQ, c01},         // 1 = (k <=. t)
      {F::make_binary(sum_r, RLT, var(k01.c_str())), "x+y", RLT, c01}};          // 0 = (k <=. t)
    for(const Case& c : cases) {
      F::Sequence seq;
      seq.push_back(exists("x", S::Real));
      seq.push_back(exists("y", S::Real));
      seq.push_back(exists("i", S::Int));
      seq.push_back(exists("j", S::Int));
      seq.push_back(exists(k5.c_str(), S::Int));
      seq.push_back(F::make_binary(var(k5.c_str()), ZEQ, F::make_z(5)));
      seq.push_back(exists(k01.c_str(), S::Real));
      seq.push_back(F::make_binary(var(k01.c_str()), REQ, c01));
      seq.push_back(c.f);
      F t = ternarize(F::make_nary(AND, std::move(seq)), VarEnv<standard_allocator>(), is_using_z);
      std::string where = std::string(string_of_sig(c.f.sig())) + " is_using_z=" + (is_using_z ? "1" : "0");
      EXPECT_EQ(count_ternaries(t), 1) << where; // `t = (i + j)` or `t = (x +. y)`.
      std::string sum = result_of(t, c.bounded == "i+j" ? ZADD : RADD);
      std::vector<F> bs = bounds_of(t, sum);
      ASSERT_EQ(bs.size(), 1) << where;
      EXPECT_EQ(bs[0].sig(), c.sig) << where;
      EXPECT_EQ(bs[0].seq(1), c.k) << where;
    }
  }
}
