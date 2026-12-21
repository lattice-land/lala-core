// Ternarization of formulas over real numbers, and over integers when the underlying domain is over floating-point numbers (`is_using_z = false`).

#include <gtest/gtest.h>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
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
  EXPECT_EQ(sort_of(t, result_of(t, RLEQ)), S::Int); // the truth constant 1.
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
