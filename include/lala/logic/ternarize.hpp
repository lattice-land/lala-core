#ifndef LALA_CORE_TERNARIZE_HPP
#define LALA_CORE_TERNARIZE_HPP

#include "ast.hpp"
#include "env.hpp"
#include "algorithm.hpp"
#include "formula_arena.hpp"

namespace lala {

/** The constants of the ternary form are named variables `__CONSTANT_<k>` (`__CONSTANT_m<k>` for `-k`).
 * The temporary variables are anonymous (see `SymID::fresh`). */
template <class F>
bool is_constant_var(const F& x) {
  if(x.is(F::LV) && x.lv().is_named()) {
    return x.lv().str().starts_with("__CONSTANT_");
  }
  return false;
}

template <class F>
int value_of_constant(const F& x) {
  assert(is_constant_var(x));
  std::string varname = x.lv().str().substr(11);
  varname[0] = varname[0] == 'm' ? '-' : varname[0];
  return std::stoi(varname);
}

template <class F>
CUDA bool is_tnf(const F& f) {
  return f.is_binary() && f.seq(0).is_variable() &&
    (f.sig() == ZEQ || f.sig() == EQUIV) &&
    f.seq(1).is_binary() && f.seq(1).seq(0).is_variable() &&
    f.seq(1).seq(1).is_variable();
}

namespace impl {
  inline bool is_neq(Sig sig) {
    return sig == ZNEQ || sig == RNEQ || sig == NEQ;
  }

  inline bool is_ternary_op(Sig sig) {
    return sig == ZMAX || sig == ZMIN || sig == ZEQ || sig == ZLEQ || (!is_logical(sig) && !is_predicate(sig) && !is_z_modulus(sig) && !is_conversion(sig));
  }
}

/** A constraint is in extended ternary form if it is either unary (without NEQ, IN) or of the form `x = (y <op> z)`. */
template <class F>
bool is_extended_ternary_form(const F& f) {
  using impl::is_neq;
  using impl::is_ternary_op;
  int vars = num_vars(f);
  return (vars == 1 && (f.is(F::E) || (f.is_binary() && !is_neq(f.sig()) && f.sig() != IN && (f.seq(0).is_variable() || f.seq(1).is_variable()) && (f.seq(0).is_constant() || f.seq(1).is_constant())))) ||
    (vars == 3 && f.is_binary() && f.sig() == ZEQ &&
       ((f.seq(0).is_variable() && f.seq(1).is_binary() && is_ternary_op(f.seq(1).sig()) && f.seq(1).seq(0).is_variable() && f.seq(1).seq(1).is_variable())
     || (f.seq(1).is_variable() && f.seq(0).is_binary() && is_ternary_op(f.seq(0).sig()) && f.seq(0).seq(0).is_variable() && f.seq(0).seq(1).is_variable())));
}

namespace impl {

template <class F, class Env>
class Ternarizer
{
public:
  using allocator_type = battery::standard_allocator;

  static bool is_neq(Sig sig) { return impl::is_neq(sig); }
  static bool is_extended_ternary_form(const F& f) { return ::lala::is_extended_ternary_form(f); }
  static bool is_ternary_op(Sig sig) { return impl::is_ternary_op(sig); }

public:
  /** The environment is helpful to recover the sort of the free variables. */
  Ternarizer(const Env& env): env(env) {}

private:
  const Env& env;
  battery::vector<F, allocator_type> conjunction;
  battery::vector<F, allocator_type> existentials;
  /** `exists_pos[s]` is the position in `existentials` of the variable whose symbol has the identifier `s`, or -1.
   * Symbols are dense (see `SymbolTable`), so this costs 4 bytes per symbol instead of a hash map entry. */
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

  F introduce_var(SymID var_name, auto sort) {
    assert(!env.contains(var_name));
    assert(!exists_pos_of(var_name).has_value());
    existentials.push_back(F::make_exists(var_name, sort));
    set_exists_pos(var_name, existentials.size() - 1);
    return F::make_lvar(var_name);
  }

  /** Temporary variables are anonymous: they take no space in the `SymbolTable`. */
  F introduce_int_var() {
    return introduce_var(SymID::fresh(), Sort<allocator_type>(Sort<allocator_type>::Int));
  }

  F introduce_bool_var() {
    return introduce_var(SymID::fresh(), Sort<allocator_type>(Sort<allocator_type>::Bool));
  }

public:
  F ternarize_constant(const F& f) {
    assert(f.is(F::Z) || f.is(F::B));
    auto index = f.to_z();
    std::string name = "__CONSTANT_" + (index < 0 ? std::string("m") : std::string("")) + std::to_string(abs(index));
    // if the constant is already a logical variable, we return it.
    SymID var_name(name);
    if (exists_pos_of(var_name).has_value() || env.contains(var_name)) {
      return F::make_lvar(var_name);
    }
    auto var = introduce_var(var_name, f.sort().value());
    conjunction.push_back(F::make_binary(var, ZEQ, f));
    return var;
  }

private:
  /** Create a unary formula if the ternary formula can be simplified. */
  bool simplify_to_unary(F x, F y, Sig sig, F z) {
    /** Unary constraint of the form `1 <=> x <= 5`, `0 <=> x <= 5` or `1 <=> x == 5`   */
    if(is_constant_var(x) && (is_constant_var(y) || is_constant_var(z)) &&
      (sig == ZLEQ || (sig == ZEQ && value_of_constant(x) == 1)))
    {
      auto yv = is_constant_var(y) ? F::make_z(value_of_constant(y)) : y;
      auto zv = is_constant_var(z) ? F::make_z(value_of_constant(z)) : z;
      if(value_of_constant(x) == 0) {
        conjunction.push_back(F::make_binary(yv, ZGT, zv));
      }
      else {
        conjunction.push_back(F::make_binary(yv, sig, zv));
      }
      return true;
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
        F t = push_ternary(introduce_int_var(), ternarize(F::make_z(0)), ZSUB, x);
        if(toplevel) {
          return ternarize(F::make_binary(t, ZNEQ, F::make_z(0)), true);
        }
        return t;
      }
      /** |x| ~~> t1 = 0 - x /\ t2 = max(x, t1) /\ t2 >= 0 */
      case ZABS: {
        F t1 = ternarize(F::make_unary(ZNEG, x));
        F t2 = introduce_int_var();
        compute(F::make_binary(t2, ZEQ, F::make_binary(x, ZMAX, t1)));
        compute(F::make_binary(t2, ZGEQ, F::make_z(0)));
        if(toplevel) {
          return ternarize(F::make_binary(t2, ZNEQ, F::make_z(0)), true);
        }
        return t2;
      }
      /** NOT x ~~> ternarize(x = 0) ~~> t = (x = 0) */
      case NOT: {
        /** At toplevel, `not x` holds when `x = 0` (for a Boolean in {0,1} as for an integer, which is true when different from 0). */
        if(toplevel) {
          compute(F::make_binary(x, ZEQ, F::make_z(0)));
          return x;
        }
        return ternarize(F::make_binary(x, ZEQ, F::make_z(0)));
      }
      /** In the ternary form, Booleans are integers in {0,1}, hence `bool2int(x)` is `x`. */
      case BOOL2INT: {
        /** At toplevel, `bool2int(x)` holds when `x = 1`. */
        if(toplevel) {
          compute(F::make_binary(x, ZEQ, F::make_z(1)));
        }
        return x;
      }
      /** int2bool(x) ~~> ternarize(x != 0) */
      case INT2BOOL: return ternarize(F::make_binary(x, ZNEQ, F::make_z(0)), toplevel);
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

  bool is_boolean(const F& f) {
    assert(f.is(F::LV));
    auto pos = exists_pos_of(f.lv());
    if(pos.has_value()) {
      return battery::get<1>(existentials[*pos].exists()).is_bool();
    }
    else {
      auto var_opt = env.variable_of(f.lv());
      if(var_opt.has_value()) {
        return var_opt->get().sort.is_bool();
      }
    }
    assert(false); // undeclared variable.
    return false;
  }

  /** Let `t` be a variable in a logical context, e.g. X OR Y.
   * If `t` is an integer, the semantics is that `t` is true whenever `t != 0`, and not only when `t == 1`.
   */
  F booleanize(const F& t, Sig sig) {
    if(is_logical(sig) && !is_boolean(t)) {
      return ternarize(F::make_binary(t, ZNEQ, F::make_z(0)));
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
     * We set t0 to be the variable and proceeds.
     * This is only valid at toplevel: below, the equality is reified (`t = (x = y op z)`), as any other predicate. */
    if(toplevel &&
       ((((f.seq(0).is_variable() || f.seq(0).is_constant()) && f.seq(1).is_binary())
     ||((f.seq(1).is_variable() || f.seq(1).is_constant()) && f.seq(0).is_binary()))
     && (f.sig() == EQUIV || f.sig() == ZEQ)))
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
      else if(is_logical(f.sig()) || is_predicate(f.sig())
        || ((f.sig() == ZMIN || f.sig() == ZMAX) && is_boolean(t1) && is_boolean(t2)))
      {
        t0 = toplevel ? ternarize_constant(F::make_z(1)) : introduce_bool_var();
      }
      else {
        t0 = toplevel ? ternarize_constant(F::make_z(1)) : introduce_int_var();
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
          return push_ternary(ternarize_constant(F::make_z(0)), t1, ZEQ, t2);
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
          return push_ternary(ternarize_constant(F::make_z(0)), t1, ZLEQ, t2);
        }
        push_ternary(ternarize(F::make_unary(NOT, t0)), t1, ZLEQ, t2);
        return t0;
      }
      // x < y ~~> y > x ~~> !(y <= x)
      case ZLT: {
        if(toplevel) {
          return push_ternary(ternarize_constant(F::make_z(0)), t2, ZLEQ, t1);
        }
        push_ternary(ternarize(F::make_unary(NOT, t0)), t2, ZLEQ, t1);
        return t0;
      }
      // x mod y ~~> x - y * (x div y)
      case ZTMOD:
      case ZEMOD:
      case ZFMOD:
      case ZCMOD: {
        /** x mod y = t ~~> x = t + y * (x div y); the value of the modulo is `t`, not `x`. */
        Sig div_sig = corresponding_z_division(f.sig());
        push_ternary(t1, t0, ZADD, ternarize(F::make_binary(t2, ZMUL, F::make_binary(t1, div_sig, t2)), false));
        return t0;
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
          compute(F::make_binary(f, ZEQ, F::make_z(1)));
          return f;
        }
        /** An integer variable holds when it is different from 0. */
        return ternarize(F::make_binary(f, ZNEQ, F::make_z(0)), true);
      }
      return f;
    }
    else if (f.is(F::Z) || f.is(F::B)) {
      if(toplevel) {
        /** A false constraint makes the formula unsatisfiable: it must be kept (a true constraint can be dropped). */
        if(f.to_z() == 0) {
          conjunction.push_back(F::make_false());
          return F::make_false();
        }
        return F::make_true();
      }
      return ternarize_constant(f);
    }
    else if (f.is(F::S)) {
      return f;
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
      set_exists_pos(battery::get<0>(f.exists()), existentials.size() - 1);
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
    return F::make_nary(AND, std::move(ternarized_formula), false);
  }
};


/** The ternarization on a `FormulaArena` (see `Ternarizer`, whose rules it follows one by one).
 * The new nodes are added to the arena, and `create` replaces the roots: the existentials, then the constraints.
 * The existentials and the constraints already in extended ternary form keep their reference. */
template <class Alloc, class Env>
class ArenaTernarizer
{
public:
  using arena_type = FormulaArena<Alloc>;
  using T = Term<Alloc>;

private:
  arena_type& arena;
  const Env& env;
  battery::vector<Ref, Alloc> conjunction;
  battery::vector<Ref, Alloc> existentials;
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

  Ref mk(Sig sig, std::initializer_list<Ref> cs) { return arena.make(sig, cs); }
  Ref k(logic_int v) { return arena.make_int(v); }
  bool is_var(Ref r) const { return r.is_var(); }
  bool is_binary(Ref r) const { return arena.is_app(r) && is_builtin(arena.op(r)) && arena.arity(r) == 2; }
  bool is_unary(Ref r) const { return arena.is_app(r) && is_builtin(arena.op(r)) && arena.arity(r) == 1; }
  Sig sig(Ref r) const { return sig_of(arena.op(r)); }
  Ref child(Ref r, size_t i) const { return arena.child(r, i); }
  bool is_constant(Ref r) const { return impl::is_constant(arena, r); }
  bool is_constant_var(Ref r) const { return ::lala::is_constant_var(T(arena, r)); }
  int value_of_constant(Ref r) const { return ::lala::value_of_constant(T(arena, r)); }

  Ref introduce_var(SymID var_name, const Sort<Alloc>& sort) {
    assert(!env.contains(var_name));
    assert(!exists_pos_of(var_name).has_value());
    existentials.push_back(arena.make_exists(var_name, sort));
    set_exists_pos(var_name, existentials.size() - 1);
    return Ref::var(var_name);
  }

  /** Temporary variables are anonymous: they take no space in the `SymbolTable`. */
  Ref introduce_int_var() { return introduce_var(SymID::fresh(), Sort<Alloc>(Sort<Alloc>::Int)); }
  Ref introduce_bool_var() { return introduce_var(SymID::fresh(), Sort<Alloc>(Sort<Alloc>::Bool)); }

public:
  ArenaTernarizer(arena_type& arena, const Env& env): arena(arena), env(env), conjunction(arena.get_allocator()), existentials(arena.get_allocator()) {}

  /** The variable `__CONSTANT_<k>`, which is equal to the constant `f` (an integer or a Boolean). */
  Ref ternarize_constant(Ref f) {
    logic_int index = impl::to_z(arena, f);
    std::string name = "__CONSTANT_" + (index < 0 ? std::string("m") : std::string("")) + std::to_string(abs(index));
    SymID var_name(name);
    if(exists_pos_of(var_name).has_value() || env.contains(var_name)) {
      return Ref::var(var_name);
    }
    auto sort = T(arena, f).sort();
    Ref var = introduce_var(var_name, *sort);
    conjunction.push_back(mk(ZEQ, {var, f}));
    return var;
  }

private:
  bool simplify_to_unary(Ref x, Ref y, Sig s, Ref z) {
    if(is_constant_var(x) && (is_constant_var(y) || is_constant_var(z)) &&
      (s == ZLEQ || (s == ZEQ && value_of_constant(x) == 1)))
    {
      Ref yv = is_constant_var(y) ? k(value_of_constant(y)) : y;
      Ref zv = is_constant_var(z) ? k(value_of_constant(z)) : z;
      if(value_of_constant(x) == 0) {
        conjunction.push_back(mk(ZGT, {yv, zv}));
      }
      else {
        conjunction.push_back(mk(s, {yv, zv}));
      }
      return true;
    }
    return false;
  }

  Ref push_ternary(Ref x, Ref y, Sig s, Ref z) {
    if(simplify_to_unary(x, y, s, z)) {
      return x;
    }
    if(s == ZSUB) {
      conjunction.push_back(mk(ZEQ, {y, mk(ZADD, {x, z})}));
      return x;
    }
    conjunction.push_back(mk(ZEQ, {x, mk(s, {y, z})}));
    return x;
  }

  Ref ternarize_unary(Ref f, bool toplevel = false) {
    Ref x = ternarize(child(f, 0));
    Sig s = sig(f);
    switch(s) {
      case ZNEG: {
        Ref t = push_ternary(introduce_int_var(), ternarize(k(0)), ZSUB, x);
        if(toplevel) {
          return ternarize(mk(ZNEQ, {t, k(0)}), true);
        }
        return t;
      }
      case ZABS: {
        Ref t1 = ternarize(mk(ZNEG, {x}));
        Ref t2 = introduce_int_var();
        compute(mk(ZEQ, {t2, mk(ZMAX, {x, t1})}));
        compute(mk(ZGEQ, {t2, k(0)}));
        if(toplevel) {
          return ternarize(mk(ZNEQ, {t2, k(0)}), true);
        }
        return t2;
      }
      case NOT: {
        if(toplevel) {
          compute(mk(ZEQ, {x, k(0)}));
          return x;
        }
        return ternarize(mk(ZEQ, {x, k(0)}));
      }
      case BOOL2INT: {
        if(toplevel) {
          compute(mk(ZEQ, {x, k(1)}));
        }
        return x;
      }
      case INT2BOOL: return ternarize(mk(ZNEQ, {x, k(0)}), toplevel);
      case MINIMIZE:
      case MAXIMIZE: {
        conjunction.push_back(mk(s, {x}));
        return x;
      }
      default: {
        printf("%% Detected during ternarization (during preprocessing): Unary operator %s not supported\n", string_of_sig(s));
        printf("%% In formula: "); arena.print(f); printf("\n");
        exit(EXIT_FAILURE);
      }
    }
  }

  bool is_boolean(Ref f) {
    assert(f.is_var());
    auto pos = exists_pos_of(f.var());
    if(pos.has_value()) {
      return arena.exists_sort(existentials[*pos]).is_bool();
    }
    auto var_opt = env.variable_of(f.var());
    if(var_opt.has_value()) {
      return var_opt->get().sort.is_bool();
    }
    assert(false); // undeclared variable.
    return false;
  }

  Ref booleanize(Ref t, Sig s) {
    if(is_logical(s) && !is_boolean(t)) {
      return ternarize(mk(ZNEQ, {t, k(0)}));
    }
    return t;
  }

  Ref ternarize_binary(Ref f, bool toplevel) {
    if(sig(f) == IN && is_var(child(f, 0)) && arena.is_set(child(f, 1))) {
      if(toplevel) {
        compute(decompose_in_constraint(arena, f));
        // The decomposition does not capture `x >= min(S) /\ x <= max(S)`, which is kept for the store (unless the decomposition is unary).
        if(arena.arity(child(f, 1)) > 1) {
          conjunction.push_back(f);
        }
        return Ref::boolean(true);
      }
      else {
        return ternarize(decompose_in_constraint(arena, f), toplevel);
      }
    }
    Ref t0;
    Ref t1;
    Ref t2;
    bool almost_ternary = false;
    // Only at toplevel (see `Ternarizer`): below, the equality is reified.
    if(toplevel &&
       ((((is_var(child(f, 0)) || is_constant(child(f, 0))) && is_binary(child(f, 1)))
     ||((is_var(child(f, 1)) || is_constant(child(f, 1))) && is_binary(child(f, 0))))
     && (sig(f) == EQUIV || sig(f) == ZEQ)))
    {
      int left = is_binary(child(f, 0));
      int right = is_binary(child(f, 1));
      if(sig(child(f, right)) == IN) {
        return ternarize(mk(sig(f), {child(f, left), decompose_in_constraint(arena, child(f, right))}), toplevel);
      }
      t0 = ternarize(child(f, left));
      f = child(f, right);
      toplevel = false;
      almost_ternary = true;
    }
    Sig s = sig(f);
    t1 = ternarize(child(f, 0));
    t1 = booleanize(t1, s);
    t2 = ternarize(child(f, 1));
    t2 = booleanize(t2, s);
    if(!almost_ternary) {
      if(toplevel && (s == ZNEQ || s == XOR || s == IMPLY || s == ZGT || s == ZLT)) {}
      else if(is_logical(s) || is_predicate(s)
        || ((s == ZMIN || s == ZMAX) && is_boolean(t1) && is_boolean(t2)))
      {
        t0 = toplevel ? ternarize_constant(k(1)) : introduce_bool_var();
      }
      else {
        t0 = toplevel ? ternarize_constant(k(1)) : introduce_int_var();
      }
    }
    switch(s) {
      case AND:
      case ZMIN: return push_ternary(t0, t1, ZMIN, t2);
      case OR:
      case ZMAX: return push_ternary(t0, t1, ZMAX, t2);
      case ZEQ:
      case EQUIV: return push_ternary(t0, t1, ZEQ, t2);
      case ZNEQ:
      case XOR: {
        if(toplevel) {
          return push_ternary(ternarize_constant(k(0)), t1, ZEQ, t2);
        }
        push_ternary(ternarize(mk(NOT, {t0})), t1, ZEQ, t2);
        return t0;
      }
      case IMPLY: return ternarize(mk(OR, {mk(NOT, {t1}), t2}), toplevel);
      case ZLEQ: return push_ternary(t0, t1, ZLEQ, t2);
      case ZGEQ: return push_ternary(t0, t2, ZLEQ, t1);
      case ZGT: {
        if(toplevel) {
          return push_ternary(ternarize_constant(k(0)), t1, ZLEQ, t2);
        }
        push_ternary(ternarize(mk(NOT, {t0})), t1, ZLEQ, t2);
        return t0;
      }
      case ZLT: {
        if(toplevel) {
          return push_ternary(ternarize_constant(k(0)), t2, ZLEQ, t1);
        }
        push_ternary(ternarize(mk(NOT, {t0})), t2, ZLEQ, t1);
        return t0;
      }
      case ZTMOD:
      case ZEMOD:
      case ZFMOD:
      case ZCMOD: {
        // x mod y = t ~~> x = t + y * (x div y); the value of the modulo is `t`, not `x`.
        Sig div_sig = corresponding_z_division(s);
        push_ternary(t1, t0, ZADD, ternarize(mk(ZMUL, {t2, mk(div_sig, {t1, t2})}), false));
        return t0;
      }
      default: {
        return push_ternary(t0, t1, s, t2);
      }
    }
  }

  std::pair<Ref, Ref> binarize_middle(Ref f) {
    size_t n = arena.arity(f);
    assert(n > 2);
    Sig s = sig(f);
    battery::vector<Ref, Alloc> left(arena.get_allocator());
    battery::vector<Ref, Alloc> right(arena.get_allocator());
    size_t i;
    for(i = 0; i < n / 2; ++i) {
      left.push_back(child(f, i));
    }
    for(; i < n; ++i) {
      right.push_back(child(f, i));
    }
    Ref l = left.size() == 1 ? left.back() : arena.make(s, battery::span<const Ref>(left.data(), left.size()));
    Ref r = right.size() == 1 ? right.back() : arena.make(s, battery::span<const Ref>(right.data(), right.size()));
    Ref tl = ternarize(l);
    Ref tr = ternarize(r);
    return {tl, tr};
  }

  Ref ternarize_nary(Ref f, bool toplevel) {
    Sig s = sig(f);
    size_t n = arena.arity(f);
    if(is_associative(s)) {
      auto [t1, t2] = binarize_middle(f);
      return ternarize(mk(s, {t1, t2}), toplevel);
    }
    Ref tmp = ternarize(mk(s, {child(f, 0), child(f, 1)}));
    for(size_t i = 2; i + 1 < n; i++) {
      tmp = ternarize(mk(s, {tmp, child(f, i)}));
    }
    return ternarize(mk(s, {tmp, child(f, n - 1)}), toplevel);
  }

  Ref ternarize(Ref f, bool toplevel = false) {
    if(f.is_var()) {
      if(toplevel) {
        if(is_boolean(f)) {
          compute(mk(ZEQ, {f, k(1)}));
          return f;
        }
        return ternarize(mk(ZNEQ, {f, k(0)}), true);
      }
      return f;
    }
    else if(f.is_bool() || arena.is_int(f)) {
      if(toplevel) {
        // A false constraint makes the formula unsatisfiable: it must be kept (see `Ternarizer`).
        if(impl::to_z(arena, f) == 0) {
          conjunction.push_back(Ref::boolean(false));
          return Ref::boolean(false);
        }
        return Ref::boolean(true);
      }
      return ternarize_constant(f);
    }
    else if(arena.is_set(f)) {
      return f;
    }
    else if(is_unary(f)) {
      return ternarize_unary(f, toplevel);
    }
    else if(is_binary(f)) {
      return ternarize_binary(f, toplevel);
    }
    else if(arena.is_app(f) && is_builtin(arena.op(f)) && arena.arity(f) > 2) {
      return ternarize_nary(f, toplevel);
    }
    printf("%% Detected during ternarization (during preprocessing): unsupported formula.");
    arena.print(f);
    printf("\n");
    exit(EXIT_FAILURE);
  }

public:
  void compute(Ref f) {
    if(arena.is_app_of(f, AND)) {
      size_t n = arena.arity(f);
      for(size_t i = 0; i < n; ++i) {
        compute(child(f, i));
      }
    }
    else if(arena.is_exists(f)) {
      existentials.push_back(f);
      set_exists_pos(arena.exists_var(f), existentials.size() - 1);
    }
    else if(!(arena.is_app(f) && !is_builtin(arena.op(f))) && !is_extended_ternary_form(T(arena, f))) {
      ternarize(f, true);
    }
    else {
      conjunction.push_back(f);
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
 * Given a formula `f`, we transform it into a conjunction of formulas of this form:
 * 1. `x <op> c` where `c` is a constant.
 * 2. `x = (y <op> z)` where `<op>` is a binary integer operator, either arithmetic or a comparison (`ZEQ`, `ZLEQ`).
 * This ternary form is used by the lala-pc/PIR solver.
 * In this form, Booleans are integers in {0,1}: `BOOL2INT` is erased and `INT2BOOL(x)` becomes `x != 0`.
 */
template <class F, class Env = VarEnv<battery::standard_allocator>>
F ternarize(const F& f, const Env& env = Env(), const std::vector<int>& constants = {}) {
  impl::Ternarizer<F, Env> ternarizer(env);
  for(int c : constants) {
    ternarizer.ternarize_constant(F::make_z(c));
  }
  ternarizer.compute(f);
  return std::move(ternarizer).create();
}

/** The stage `ternarize` on a `FormulaArena`: the roots are replaced by their ternary form (see `ternarize` on `TFormula`), written in the same arena. */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
void ternarize(FormulaArena<Alloc>& arena, const Env& env = Env(), const std::vector<int>& constants = {}) {
  impl::ArenaTernarizer<Alloc, Env> ternarizer(arena, env);
  for(int c : constants) {
    ternarizer.ternarize_constant(arena.make_int(c));
  }
  battery::vector<Ref, Alloc> input(arena.get_allocator());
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
