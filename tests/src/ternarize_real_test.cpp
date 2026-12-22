// Ternarization of formulas over real numbers, and of any formula when the ternary form is interpreted in a store of floating-point numbers (`is_using_z = false`).

#include <gtest/gtest.h>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "builders.hpp"
#include "lala/logic/ternarize.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

namespace {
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

  T real_of(const logic_real& r) { return real(battery::get<0>(r), battery::get<1>(r)); }

  /** `var x, y, z: real; var i, j: int; var b: bool` and the constraints `cs`. */
  T model(std::initializer_list<T> cs) {
    std::vector<T> v{exists("x", S::Real), exists("y", S::Real), exists("z", S::Real), exists("i", S::Int), exists("j", S::Int), exists("b", S::Bool)};
    v.insert(v.end(), cs.begin(), cs.end());
    return conj(v);
  }

  std::string name_of(Term v) { return v.var().is_named() ? v.var().str() : "_"; }

  /** The ternary form of `term` (a term of `test_arena()`). */
  struct TNF {
    Arena a;

    TNF(T term, bool is_using_z) {
      set_roots(a, term);
      ternarize(a, VarEnv<standard_allocator>(), {}, is_using_z);
    }

    std::vector<Term> roots() const {
      std::vector<Term> res;
      for(size_t i = 0; i < a.roots().size(); ++i) { res.push_back(a.roots()[i]); }
      return res;
    }

    /** The sort of the variable `x` declared in the ternary form. */
    std::optional<S> sort_of(SymID x) const {
      for(Term r : roots()) {
        if(a.is_exists(r) && a.exists_var(r) == x) { return a.exists_sort(r); }
      }
      return {};
    }

    /** The variables declared by the ternarization: the anonymous temporaries and the constants. */
    std::vector<SymID> introduced() const {
      std::vector<SymID> res;
      for(Term r : roots()) {
        if(a.is_exists(r) && (!a.exists_var(r).is_named() || is_constant_var(Term::var(a.exists_var(r))))) {
          res.push_back(a.exists_var(r));
        }
      }
      return res;
    }

    int temporaries() const {
      int n = 0;
      for(SymID x : introduced()) { n += !x.is_named(); }
      return n;
    }

    int constants() const {
      int n = 0;
      for(SymID x : introduced()) { n += x.is_named(); }
      return n;
    }

    bool is_ternary(Term c) const {
      return a.is_binary(c) && a.op(c) == sig::ZEQ && a.child(c, 0).is_var() && a.is_binary(a.child(c, 1));
    }

    /** The ternary constraints `x = (y <op> z)`. */
    std::vector<Term> ternaries(SymID op) const {
      std::vector<Term> res;
      for(Term c : roots()) {
        if(is_ternary(c) && a.op(a.child(c, 1)) == op) { res.push_back(c); }
      }
      return res;
    }

    int count_ternaries() const {
      int n = 0;
      for(Term c : roots()) { n += is_ternary(c); }
      return n;
    }

    /** The unary constraints `x <s> k` on the variable `x`, where `k` is a number. */
    std::vector<Term> bounds(SymID x) const {
      std::vector<Term> res;
      for(Term c : roots()) {
        if(a.is_binary(c) && a.child(c, 0).is_var() && a.child(c, 0).var() == x && (a.is_int(a.child(c, 1)) || a.is_real(a.child(c, 1)))) {
          res.push_back(c);
        }
      }
      return res;
    }

    /** The result `x` of the unique ternary constraint `x = (y <op> z)`. */
    SymID result_of(SymID op) const {
      auto ts = ternaries(op);
      EXPECT_EQ(ts.size(), 1) << "expected a single ternary constraint with the operator " << string_of_sig(op);
      return ts.empty() ? SymID() : a.child(ts[0], 0).var();
    }

    /** `true` if `t` is the number `k`, a term of `test_arena()`. */
    bool is_value(Term t, T k) const {
      if(ta.is_real(k)) {
        return a.is_real(t) && std::bit_cast<uint64_t>(battery::get<0>(a.real(t))) == std::bit_cast<uint64_t>(battery::get<0>(ta.real(k)))
          && std::bit_cast<uint64_t>(battery::get<1>(a.real(t))) == std::bit_cast<uint64_t>(battery::get<1>(ta.real(k)));
      }
      return a.is_int(t) && a.to_z(t) == ta.to_z(k);
    }
  };

  std::string mode(bool is_using_z) { return is_using_z ? " (integer store)" : " (floating-point store)"; }
}

/** The readable part of the name of a decimal literal parsed with outward rounding is this literal (normalized), and it lies in the interval. */
TEST(TernarizeReal, RealConstantNamesShowTheLiteral) {
  const std::pair<const char*, const char*> literals[] = {
    {"0.1", "0.1"}, {"3.14159", "3.14159"}, {"123456.789", "123456.789"}, {"0.000123", "0.000123"},
    {"0.333333333333333", "0.333333333333333"}, {"2.5e-7", "2.5em07"}, {"6.02214076e23", "6.02214076e23"},
    {"1e300", "1e300"}, {"1e-300", "1em300"}, {"-42.125", "m42.125"}, {"100", "100"}, {"0.0", "0"}};
  for(auto [literal, readable] : literals) {
    logic_real r = parse_real(literal);
    std::string name = real_constant_name(r);
    std::string expected = real_constant_prefix + readable + "_";
    EXPECT_TRUE(name.starts_with(expected)) << literal << " is named " << name;
    // The readable value (with `m` replaced by `-`) is in `[lb..ub]`: rounding it down (resp. up) does not go below `lb` (resp. above `ub`).
    std::string value = readable;
    for(char& c : value) { if(c == 'm') { c = '-'; } }
    logic_real v = parse_real(value.c_str());
    EXPECT_GE(battery::get<0>(v), battery::get<0>(r)) << literal;
    EXPECT_LE(battery::get<1>(v), battery::get<1>(r)) << literal;
  }
}

TEST(TernarizeReal, RealConstantNamesAreExact) {
  const double values[] = {0.0, -0.0, 1.0, 2.5, -3.75, 0.1, 1e-9, 2e-9, 1e300, -1e-300,
    std::nextafter(1.0, 2.0), INFINITY, -INFINITY};
  for(double lb : values) {
    for(double ub : values) {
      std::string name = real_constant_name(battery::make_tuple(lb, ub));
      T c = var(name.c_str());
      EXPECT_TRUE(is_constant_var(c));
      EXPECT_TRUE(is_real_constant_var(c));
      EXPECT_FALSE(is_int_constant_var(c));
      logic_real r = value_of_real_constant(c);
      EXPECT_EQ(std::bit_cast<uint64_t>(battery::get<0>(r)), std::bit_cast<uint64_t>(lb));
      EXPECT_EQ(std::bit_cast<uint64_t>(battery::get<1>(r)), std::bit_cast<uint64_t>(ub));
    }
  }
  // The name starts with a readable value, followed by the exact bit patterns.
  EXPECT_EQ(real_constant_name(battery::make_tuple(2.5, 2.5)), "__CONSTANT_R_2.5_4004000000000000_4004000000000000");
  EXPECT_EQ(real_constant_name(battery::make_tuple(1.0, 1.0)), "__CONSTANT_R_1_3ff0000000000000_3ff0000000000000");
  EXPECT_EQ(real_constant_name(battery::make_tuple(-3.75, -3.75)), "__CONSTANT_R_m3.75_c00e000000000000_c00e000000000000");
  // 0.1 and 1e-9 are not representable: they are approximated by the two consecutive doubles around them.
  logic_real r01 = parse_real("0.1");
  EXPECT_LT(battery::get<0>(r01), battery::get<1>(r01));
  EXPECT_EQ(std::nextafter(battery::get<0>(r01), INFINITY), battery::get<1>(r01));
  // The readable part is the real number itself, the bits are the floating-point bounds.
  EXPECT_EQ(real_constant_name(r01), "__CONSTANT_R_0.1_3fb9999999999999_3fb999999999999a");
  EXPECT_EQ(real_constant_name(parse_real("-0.1")), "__CONSTANT_R_m0.1_bfb999999999999a_bfb9999999999999");
  EXPECT_EQ(real_constant_name(parse_real("1e-9")), "__CONSTANT_R_1em09_3e112e0be826d694_3e112e0be826d695");
  EXPECT_EQ(real_constant_name(parse_real("2.5")), "__CONSTANT_R_2.5_4004000000000000_4004000000000000");
  // The singleton of the double nearest to 0.1 is not 0.1: its readable part is the exact value of this double.
  EXPECT_EQ(real_constant_name(battery::make_tuple(0.1, 0.1)), "__CONSTANT_R_0.1000000000000000055511151231257827021181583404541015625_3fb999999999999a_3fb999999999999a");
  EXPECT_EQ(real_constant_name(battery::make_tuple(-0.0, 0.0)), "__CONSTANT_R_0_8000000000000000_0000000000000000");
  // A larger interval does not approximate a single real number: both bounds are shown.
  EXPECT_EQ(real_constant_name(battery::make_tuple(-1.0, 2.0)), "__CONSTANT_R_m1_2_bff0000000000000_4000000000000000");
  EXPECT_EQ(real_constant_name(battery::make_tuple(-INFINITY, INFINITY)), "__CONSTANT_R_minf_inf_fff0000000000000_7ff0000000000000");
  // Values printed identically with `%f` must not share a name.
  EXPECT_NE(real_constant_name(parse_real("1e-9")), real_constant_name(parse_real("2e-9")));
  // A real constant is never read as an integer one, and conversely.
  T one_z = var(int_constant_name(1).c_str());
  T m5_z = var(int_constant_name(-5).c_str());
  T one_r = var(real_constant_name(battery::make_tuple(1.0, 1.0)).c_str());
  EXPECT_EQ(int_constant_name(-5), "__CONSTANT_m5");
  EXPECT_TRUE(is_int_constant_var(one_z));
  EXPECT_FALSE(is_real_constant_var(one_z));
  EXPECT_EQ(value_of_constant(one_z), 1);
  EXPECT_EQ(value_of_constant(m5_z), -5);
  EXPECT_TRUE(constant_equals(one_z, 1));
  EXPECT_TRUE(constant_equals(one_r, 1));
  EXPECT_FALSE(constant_equals(one_r, 0));
}

/** The temporary variable of a real operation is a real, whatever the store. It used to be an integer. */
TEST(TernarizeReal, RealOperationHasRealTemporary) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(binary(var("x"), sig::RADD, var("y")), sig::RLEQ, var("z"))}), is_using_z);
    EXPECT_TRUE(t.sort_of(t.result_of(sig::RADD))->is_real()) << mode(is_using_z);
  }
  TNF tz(model({binary(binary(var("i"), sig::ZADD, var("j")), sig::ZLEQ, var("i"))}), true);
  EXPECT_TRUE(tz.sort_of(tz.result_of(sig::ZADD))->is_int());
  TNF tr(model({binary(binary(var("i"), sig::ZADD, var("j")), sig::ZLEQ, var("i"))}), false);
  EXPECT_TRUE(tr.sort_of(tr.result_of(sig::ZADD))->is_real());
}

/** Over a store of integers, the temporaries of predicates and connectives are Booleans.
 * Over a store of floating-point numbers, every temporary and every constant introduced is a real, also the truth constants `0` and `1`. */
TEST(TernarizeReal, TemporariesAndConstantsOfTheStore) {
  T f = model({
    binary(var("b"), sig::EQUIV, binary(binary(var("x"), sig::RLEQ, var("y")), sig::AND, binary(var("y"), sig::RLEQ, var("z")))),
    binary(var("i"), sig::ZNEQ, var("j")),
    binary(var("i"), sig::ZLT, var("j")),
    unary(sig::NOT, binary(var("x"), sig::RLEQ, real(1.0))),
    binary(binary(var("i"), sig::ZLEQ, var("j")), sig::OR, binary(var("x"), sig::RLT, var("y")))});
  TNF tz(f, true);
  EXPECT_TRUE(tz.sort_of(tz.a.child(tz.ternaries(sig::ZMAX)[0], 1, 0).var())->is_bool());
  TNF tr(f, false);
  for(SymID x : tr.introduced()) {
    EXPECT_TRUE(tr.sort_of(x)->is_real()) << name_of(Term::var(x));
    EXPECT_FALSE(is_int_constant_var(Term::var(x))) << name_of(Term::var(x));
  }
}

/** A real constant is the variable `__CONSTANT_R_*` of sort real, defined by `c =. [lb..ub]`. A real literal used to stop the ternarization ("unsupported formula"). */
TEST(TernarizeReal, RealConstant) {
  logic_real r01 = parse_real("0.1");
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(binary(var("x"), sig::RADD, var("y")), sig::RLEQ, binary(var("z"), sig::RADD, real_of(r01)))}), is_using_z);
    SymID c(real_constant_name(r01));
    ASSERT_TRUE(t.sort_of(c).has_value()) << mode(is_using_z);
    EXPECT_TRUE(t.sort_of(c)->is_real());
    std::vector<Term> def = t.bounds(c);
    ASSERT_EQ(def.size(), 1);
    EXPECT_EQ(t.a.op(def[0]), sig::REQ);
    EXPECT_TRUE(t.is_value(t.a.child(def[0], 1), real_of(r01)));
  }
}

/** `y =. -.x` ~~> `0 = (t +. x)` with `t` real, whatever the store. Used to stop with "Unary operator -. not supported". */
TEST(TernarizeReal, RealNegation) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(var("y"), sig::REQ, unary(sig::RNEG, var("x")))}), is_using_z);
    auto adds = t.ternaries(sig::RADD);
    ASSERT_EQ(adds.size(), 1) << mode(is_using_z);
    Term c = adds[0];
    EXPECT_TRUE(constant_equals(t.a.child(c, 0), 0));
    EXPECT_TRUE(is_real_constant_var(t.a.child(c, 0)));
    EXPECT_EQ(t.a.child(c, 1, 1).var(), SymID("x"));
    EXPECT_TRUE(t.sort_of(t.a.child(c, 1, 0).var())->is_real()) << mode(is_using_z);
    EXPECT_TRUE(t.ternaries(sig::RSUB).empty());
  }
}

/** `y =. abs(x)` ~~> `0 = (t1 +. x) /\ t2 = max(x, t1) /\ t2 >=. 0`, `t1` and `t2` real. */
TEST(TernarizeReal, RealAbsoluteValue) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(var("y"), sig::REQ, unary(sig::RABS, var("x")))}), is_using_z);
    auto neg = t.ternaries(sig::RADD);
    auto max = t.ternaries(sig::RMAX);
    ASSERT_EQ(neg.size(), 1) << mode(is_using_z);
    ASSERT_EQ(max.size(), 1) << mode(is_using_z);
    SymID t1 = t.a.child(neg[0], 1, 0).var();
    SymID t2 = t.a.child(max[0], 0).var();
    EXPECT_EQ(t.a.child(max[0], 1, 0).var(), SymID("x"));
    EXPECT_EQ(t.a.child(max[0], 1, 1).var(), t1);
    EXPECT_TRUE(t.sort_of(t1)->is_real());
    EXPECT_TRUE(t.sort_of(t2)->is_real());
    auto nonneg = t.bounds(t2);
    ASSERT_EQ(nonneg.size(), 1) << mode(is_using_z);
    EXPECT_EQ(t.a.op(nonneg[0]), sig::RGEQ);
    EXPECT_TRUE(t.is_value(t.a.child(nonneg[0], 1), real(0.0)));
  }
}

/** `x =. int2real(i)` is `x =. i`: no temporary variable. */
TEST(TernarizeReal, IntToRealIsErased) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(var("x"), sig::REQ, unary(sig::INT2REAL, var("i")))}), is_using_z);
    EXPECT_EQ(t.temporaries(), 0) << mode(is_using_z);
    auto eqs = t.ternaries(sig::REQ);
    ASSERT_EQ(eqs.size(), 1);
    EXPECT_EQ(t.a.child(eqs[0], 1, 0).var(), SymID("x"));
    EXPECT_EQ(t.a.child(eqs[0], 1, 1).var(), SymID("i"));
  }
}

/** `z =. x -. y` is `x = (z +. y)`, as over integers. */
TEST(TernarizeReal, RealSubtraction) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(var("z"), sig::REQ, binary(var("x"), sig::RSUB, var("y")))}), is_using_z);
    EXPECT_EQ(t.temporaries(), 0) << mode(is_using_z);
    EXPECT_TRUE(t.ternaries(sig::RSUB).empty());
    auto adds = t.ternaries(sig::RADD);
    ASSERT_EQ(adds.size(), 1);
    EXPECT_EQ(t.a.child(adds[0], 0).var(), SymID("x"));
    EXPECT_EQ(t.a.child(adds[0], 1, 0).var(), SymID("z"));
    EXPECT_EQ(t.a.child(adds[0], 1, 1).var(), SymID("y"));
  }
}

/** `(x +. x) =. y` (as `float_plus`) is `y = (x +. x)`: no temporary variable and no equality constraint.
 * It used to be `t = (x +. x) /\ 1 = (t =. y)` because only `sig::ZEQ` and `sig::EQUIV` were recognized. */
TEST(TernarizeReal, RealEquationDefinesItsVariable) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(binary(var("x"), sig::RADD, var("x")), sig::REQ, var("y"))}), is_using_z);
    EXPECT_EQ(t.temporaries(), 0) << mode(is_using_z);
    EXPECT_EQ(t.result_of(sig::RADD), SymID("y"));
    EXPECT_TRUE(t.ternaries(sig::REQ).empty()) << mode(is_using_z);
  }
  // With a constant on the other side: `2.5 =. x *. y` is `2.5 = (x *. y)`.
  TNF t(model({binary(real(2.5), sig::REQ, binary(var("x"), sig::RMUL, var("y")))}), false);
  EXPECT_EQ(t.temporaries(), 0);
  EXPECT_EQ(t.result_of(sig::RMUL), SymID(real_constant_name(battery::make_tuple(2.5, 2.5))));
}

/** `2x +. 3y +. 4x =. 1.5` (as `float_lin_eq`): the sum is split in two halves, and the constant 1.5 is the result of the last addition.
 * It used to have one more temporary variable `t` and the constraint `1 = (t =. 1.5)`. */
TEST(TernarizeReal, LinearEquation) {
  logic_real c = parse_real("1.5");
  T rsum = app(sig::RADD, {binary(real(2.0), sig::RMUL, var("x")), binary(real(3.0), sig::RMUL, var("y")), binary(real(4.0), sig::RMUL, var("x"))});
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(rsum, sig::REQ, real_of(c))}), is_using_z);
    EXPECT_EQ(t.temporaries(), 4) << mode(is_using_z); // 3 products and 1 addition.
    auto sums = t.ternaries(sig::RADD);
    ASSERT_EQ(sums.size(), 2);
    bool constant_is_result = false;
    for(Term s : sums) { constant_is_result |= t.a.child(s, 0).var() == SymID(real_constant_name(c)); }
    EXPECT_TRUE(constant_is_result) << mode(is_using_z);
    EXPECT_TRUE(t.ternaries(sig::REQ).empty()) << mode(is_using_z);
  }
  // Same over integers (as `int_lin_eq`).
  T zsum = app(sig::ZADD, {binary(z(2), sig::ZMUL, var("i")), binary(z(3), sig::ZMUL, var("j")), binary(z(4), sig::ZMUL, var("i"))});
  TNF t(model({binary(zsum, sig::ZEQ, z(5))}), true);
  EXPECT_EQ(t.temporaries(), 4);
  auto sums = t.ternaries(sig::ZADD);
  ASSERT_EQ(sums.size(), 2);
  bool constant_is_result = false;
  for(Term s : sums) { constant_is_result |= t.a.child(s, 0).var() == SymID(int_constant_name(5)); }
  EXPECT_TRUE(constant_is_result);
  EXPECT_TRUE(t.ternaries(sig::ZEQ).empty());
}

/** Below the toplevel, a real equation is reified: `b \/ (z =. x +. y)` must not post `z = (x +. y)`. */
TEST(TernarizeReal, NestedRealEquationIsReified) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({binary(var("b"), sig::OR, binary(var("z"), sig::REQ, binary(var("x"), sig::RADD, var("y"))))}), is_using_z);
    EXPECT_NE(t.result_of(sig::RADD), SymID("z")) << mode(is_using_z);
    auto eqs = t.ternaries(sig::REQ);
    ASSERT_EQ(eqs.size(), 1) << mode(is_using_z);
    EXPECT_EQ(t.a.child(eqs[0], 1, 0).var(), SymID("z"));
  }
}

/** Unchanged: an equality between two function applications, or with a unary function, still needs an equality constraint. */
TEST(TernarizeReal, EquationsThatAreNotAlmostTernary) {
  TNF t(model({binary(binary(var("x"), sig::RADD, var("y")), sig::REQ, binary(var("x"), sig::RMUL, var("y")))}), false);
  EXPECT_EQ(t.ternaries(sig::REQ).size(), 1);
  EXPECT_EQ(t.temporaries(), 2);
  TNF u(model({binary(var("y"), sig::REQ, unary(sig::RNEG, var("x")))}), false);
  EXPECT_EQ(u.ternaries(sig::REQ).size(), 1);
}

namespace {
  struct Comparison {
    SymID sig;     // The comparison `u <sig> v`.
    SymID op;      // The comparison of its ternary form `c = (u' <op> v')`.
    bool swapped;  // `(u', v')` is `(v, u)` instead of `(u, v)`.
    int truth;     // The constant `c` at toplevel.
  };

  /** Each comparison is rewritten with `=` or `<=` of its own carrier (`=.` and `<=.` for the real ones). */
  const Comparison comparisons[] = {
    {sig::ZLEQ, sig::ZLEQ, false, 1}, {sig::ZGEQ, sig::ZLEQ, true, 1}, {sig::ZGT, sig::ZLEQ, false, 0}, {sig::ZLT, sig::ZLEQ, true, 0}, {sig::ZNEQ, sig::ZEQ, false, 0},
    {sig::RLEQ, sig::RLEQ, false, 1}, {sig::RGEQ, sig::RLEQ, true, 1}, {sig::RGT, sig::RLEQ, false, 0}, {sig::RLT, sig::RLEQ, true, 0}, {sig::RNEQ, sig::REQ, false, 0}};

  bool is_real_comparison(SymID s) { return is_r_comparison(s); }
}

/** `u <sig> v` at toplevel is `c = (u' <op> v')` with the constant `c` (0 for a negated comparison), without temporary variable.
 * The real comparisons `>=.`, `>.`, `<.` and `!=.` used to be kept as they are, e.g. `1 = (x <. y)`, which the propagators do not support. */
TEST(TernarizeReal, ComparisonsAreRewrittenWithEqAndLeq) {
  for(bool is_using_z : {true, false}) {
    for(const Comparison& cmp : comparisons) {
      bool r = is_real_comparison(cmp.sig);
      const char* u = r ? "x" : "i";
      const char* v = r ? "y" : "j";
      TNF t(model({binary(var(u), cmp.sig, var(v))}), is_using_z);
      std::string where = std::string(string_of_sig(cmp.sig)) + mode(is_using_z);
      EXPECT_EQ(t.temporaries(), 0) << where;
      EXPECT_EQ(t.count_ternaries(), 1) << where;
      EXPECT_EQ(t.constants(), 1) << where; // No constant `1` for a negated comparison.
      auto cs = t.ternaries(cmp.op);
      ASSERT_EQ(cs.size(), 1) << where;
      Term c = cs[0];
      EXPECT_TRUE(constant_equals(t.a.child(c, 0), cmp.truth)) << where;
      EXPECT_EQ(t.a.child(c, 1, 0).var(), SymID(cmp.swapped ? v : u)) << where;
      EXPECT_EQ(t.a.child(c, 1, 1).var(), SymID(cmp.swapped ? u : v)) << where;
    }
  }
}

/** `b <=> u <sig> v`: `b` is the result of `b = (u' <op> v')`, or, for a negated comparison, `nb = (u' <op> v') /\ nb = (b = 0)`. */
TEST(TernarizeReal, ReifiedComparisonsAreRewrittenWithEqAndLeq) {
  for(bool is_using_z : {true, false}) {
    for(const Comparison& cmp : comparisons) {
      bool r = is_real_comparison(cmp.sig);
      const char* u = r ? "x" : "i";
      const char* v = r ? "y" : "j";
      TNF t(model({binary(var("b"), sig::EQUIV, binary(var(u), cmp.sig, var(v)))}), is_using_z);
      std::string where = std::string(string_of_sig(cmp.sig)) + mode(is_using_z);
      auto cs = t.ternaries(cmp.op);
      if(cmp.truth == 1) {
        ASSERT_EQ(cs.size(), 1) << where;
        EXPECT_EQ(t.a.child(cs[0], 0).var(), SymID("b")) << where;
        EXPECT_EQ(t.temporaries(), 0) << where;
        continue;
      }
      EXPECT_EQ(t.temporaries(), 1) << where;
      // `nb = (u' <op> v')` (with `!=`, the negation `nb = (b = 0)` is a second `=` constraint).
      Term c = Term::boolean(false);
      for(Term x : cs) {
        if(t.a.child(x, 1, 0).var() == SymID(cmp.swapped ? v : u)) { c = x; }
      }
      ASSERT_TRUE(c.is_var() || t.is_ternary(c)) << where;
      SymID nb = t.a.child(c, 0).var();
      EXPECT_NE(nb, SymID("b")) << where;
      bool negation = false;
      for(Term n : t.ternaries(sig::ZEQ)) {
        negation |= t.a.child(n, 0).var() == nb && t.a.child(n, 1, 0).is_var() && t.a.child(n, 1, 0).var() == SymID("b") && constant_equals(t.a.child(n, 1, 1), 0);
      }
      EXPECT_TRUE(negation) << where;
    }
  }
}

namespace {
  struct Bound {
    bool real;          // Over `x, y` (real) or `i, j` (integer).
    bool number_first;  // `k <sig> u` instead of `u <sig> k`.
    SymID sig;          // The order in the source.
    SymID bound;        // The order of the bound `t <bound> k`.
  };

  const Bound bounds[] = {
    {false, false, sig::ZLEQ, sig::ZLEQ}, {false, false, sig::ZGEQ, sig::ZGEQ}, {false, false, sig::ZLT, sig::ZLT}, {false, false, sig::ZGT, sig::ZGT},
    {false, true, sig::ZLEQ, sig::ZGEQ}, {false, true, sig::ZGEQ, sig::ZLEQ}, {false, true, sig::ZLT, sig::ZGT}, {false, true, sig::ZGT, sig::ZLT},
    {true, false, sig::RLEQ, sig::RLEQ}, {true, false, sig::RGEQ, sig::RGEQ}, {true, false, sig::RLT, sig::RLT}, {true, false, sig::RGT, sig::RGT},
    {true, true, sig::RLEQ, sig::RGEQ}, {true, true, sig::RGEQ, sig::RLEQ}, {true, true, sig::RLT, sig::RGT}, {true, true, sig::RGT, sig::RLT}};
}

/** At toplevel, `u <sig> k` is `t = u /\ t <sig> k`, and `k <sig> u` is `t = u /\ t <sig'> k` (`sig'` the converse of `sig`).
 * No constant is created: it used to be the ternary constraint `1 = (t <= __CONSTANT_5)` with the constants `1` and `5`.
 * The number `k` is kept as it is, in particular the interval of a real number which is not representable (e.g., 0.1). */
TEST(TernarizeReal, OrderWithNumberIsABound) {
  T k01 = real_of(parse_real("0.1"));
  for(bool is_using_z : {true, false}) {
    for(const Bound& b : bounds) {
      T u = binary(var(b.real ? "x" : "i"), b.real ? sig::RADD : sig::ZADD, var(b.real ? "y" : "j"));
      T k = b.real ? k01 : z(5);
      TNF t(model({b.number_first ? binary(k, b.sig, u) : binary(u, b.sig, k)}), is_using_z);
      std::string where = std::string(string_of_sig(b.sig)) + (b.number_first ? " (number first)" : "") + mode(is_using_z);
      EXPECT_EQ(t.constants(), 0) << where;
      EXPECT_EQ(t.count_ternaries(), 1) << where; // `t = u`.
      auto bs = t.bounds(t.result_of(b.real ? sig::RADD : sig::ZADD));
      ASSERT_EQ(bs.size(), 1) << where;
      EXPECT_EQ(t.a.op(bs[0]), b.bound) << where;
      EXPECT_TRUE(t.is_value(t.a.child(bs[0], 1), k)) << where;
    }
  }
}

/** A comparison between two terms is not a bound, neither is `!=`. */
TEST(TernarizeReal, OrderBetweenTermsIsNotABound) {
  for(bool is_using_z : {true, false}) {
    TNF t(model({
      binary(binary(var("x"), sig::RADD, var("y")), sig::RLEQ, var("x")),
      binary(binary(var("i"), sig::ZADD, var("j")), sig::ZNEQ, z(5))}), is_using_z);
    EXPECT_EQ(t.ternaries(sig::RLEQ).size(), 1) << mode(is_using_z);
    auto neq = t.ternaries(sig::ZEQ);
    ASSERT_EQ(neq.size(), 1) << mode(is_using_z);
    EXPECT_TRUE(constant_equals(t.a.child(neq[0], 0), 0));
    EXPECT_EQ(t.a.child(neq[0], 1, 1).var(), SymID(int_constant_name(5)));
  }
}

/** When the constant is already a variable (e.g., in a formula ternarized before), `c = (t <= k)` is simplified into a bound, with `k` replaced by its value. */
TEST(TernarizeReal, SimplifyToUnaryWithConstantVariables) {
  logic_real r01 = parse_real("0.1");
  std::string k01 = real_constant_name(r01);
  std::string k5 = int_constant_name(5);
  T sum_z = binary(var("i"), sig::ZADD, var("j"));
  T sum_r = binary(var("x"), sig::RADD, var("y"));
  struct Case { T term; bool real; SymID bound; T k; };
  const Case cases[] = {
    {binary(sum_z, sig::ZLEQ, var(k5.c_str())), false, sig::ZLEQ, z(5)},      // 1 = (t <= k)
    {binary(sum_z, sig::ZGT, var(k5.c_str())), false, sig::ZGT, z(5)},        // 0 = (t <= k)
    {binary(var(k5.c_str()), sig::ZLT, sum_z), false, sig::ZGT, z(5)},        // 0 = (t <= k), `k` first
    {binary(sum_r, sig::RGEQ, var(k01.c_str())), true, sig::RGEQ, real_of(r01)}, // 1 = (k <=. t)
    {binary(sum_r, sig::RLT, var(k01.c_str())), true, sig::RLT, real_of(r01)}};  // 0 = (k <=. t)
  for(bool is_using_z : {true, false}) {
    for(const Case& c : cases) {
      T f = model({
        exists(k5.c_str(), S::Int), binary(var(k5.c_str()), sig::ZEQ, z(5)),
        exists(k01.c_str(), S::Real), binary(var(k01.c_str()), sig::REQ, real_of(r01)),
        c.term});
      TNF t(f, is_using_z);
      std::string where = std::string(string_of_sig(ta.op(c.term))) + mode(is_using_z);
      EXPECT_EQ(t.count_ternaries(), 1) << where; // `t = u`.
      auto bs = t.bounds(t.result_of(c.real ? sig::RADD : sig::ZADD));
      ASSERT_EQ(bs.size(), 1) << where;
      EXPECT_EQ(t.a.op(bs[0]), c.bound) << where;
      EXPECT_TRUE(t.is_value(t.a.child(bs[0], 1), c.k)) << where;
    }
  }
}
