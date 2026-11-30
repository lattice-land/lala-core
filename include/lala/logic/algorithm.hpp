// Copyright 2022 Pierre Talbot

#ifndef LALA_CORE_ALGORITHM_HPP
#define LALA_CORE_ALGORITHM_HPP

#include "ast.hpp"
#include "formula_arena.hpp"
#include <map>
#include <optional>
#include <unordered_map>

namespace lala {

/* The read-only functions are templated on the formula `F`, which is either a `TFormula` or a `Term` of a `FormulaArena`: they only use the accessors common to both. */

namespace impl {
  /** The children of an application of a built-in (`Seq`) or extended (`ESeq`) symbol. */
  template <class F>
  CUDA decltype(auto) children_of(const F& f) {
    if(f.is(F::Seq)) {
      return f.seq();
    }
    else {
      return f.eseq();
    }
  }
}

/** \return `true` if the formula `f` has the shape `variable <sig> constant`. */
template<class F>
CUDA NI bool is_v_op_constant(const F& f, Sig sig) {
  return f.is(F::Seq)
    && f.sig() == sig
    && f.seq(0).is(F::LV)
    && f.seq(1).is_constant();
}

/** \return `true` if the formula `f` has the shape `variable op integer constant`, e.g., `x < 4`. */
template<class F>
CUDA NI bool is_v_op_z(const F& f, Sig sig) {
  return f.is(F::Seq)
    && f.sig() == sig
    && f.seq(0).is(F::LV)
    && f.seq(1).is(F::Z);
}

/** \return `true` if the formula `f` has the shape `variable = variable` (integer, real or polymorphic equality) or `variable <=> variable`. */
template<class F>
CUDA NI bool is_var_equality(const F& f) {
  return f.is(F::Seq)
    && (f.sig() == ZEQ || f.sig() == REQ || f.sig() == EQ || f.sig() == EQUIV)
    && f.seq(0).is(F::LV)
    && f.seq(1).is(F::LV);
}

template<class Allocator = battery::standard_allocator>
CUDA NI TFormula<Allocator> make_v_op_z(SymID v, Sig sig, logic_int z, const Allocator& allocator = Allocator()) {
  using F = TFormula<Allocator>;
  return F::make_binary(F::make_lvar(std::move(v)), sig, F::make_z(z), allocator);
}

/** Instantiates the polymorphic comparison `op` (`EQ`, `NEQ`, `LEQ`, `GEQ`, `LT` or `GT`) at the sort of `f`, as given by `f.sort()`:
 * - Real numbers: the `R*` comparison (e.g., `RLEQ`).
 * - Sets: `op` itself, since the polymorphic comparisons are the lexicographic order on sets, which has no monomorphic symbol. The inclusion order is `SUBSETEQ`, `SUPSETEQ`, etc.
 * - Otherwise: the `Z*` comparison (e.g., `ZLEQ`). This covers integers, Booleans, and the formulas whose sort cannot be recovered without an environment (e.g., variables).
 */
template <class F>
CUDA Sig instantiate_op(Sig op, const F& f) {
  assert(is_polymorphic_comparison(op));
  auto sort = f.sort();
  if(sort.has_value() && sort->is_set()) {
    return op;
  }
  bool real = sort.has_value() && sort->is_real();
  switch(op) {
    case EQ: return real ? REQ : ZEQ;
    case NEQ: return real ? RNEQ : ZNEQ;
    case LEQ: return real ? RLEQ : ZLEQ;
    case GEQ: return real ? RGEQ : ZGEQ;
    case LT: return real ? RLT : ZLT;
    default: return real ? RGT : ZGT;
  }
}

/** The equality predicate suited to a sort: `EQUIV` for Booleans, `ZEQ` for integers, `REQ` for real numbers and the polymorphic `EQ` otherwise (sets). */
template <class Allocator>
CUDA NI Sig eq_of_sort(const Sort<Allocator>& sort) {
  if(sort.is_bool()) { return EQUIV; }
  else if(sort.is_int()) { return ZEQ; }
  else if(sort.is_real()) { return REQ; }
  else { return EQ; }
}

/** The equality predicate suited to the result of the function symbol `sig` (the polymorphic `EQ` when the result sort depends on the arguments). */
template <class Allocator = battery::standard_allocator>
CUDA NI Sig eq_of_result(Sig sig) {
  auto sort = result_sort_of<Allocator>(sig);
  return sort.has_value() ? eq_of_sort(*sort) : EQ;
}

/** The equality predicate suited to the constant `c`. */
template <class F>
CUDA NI Sig eq_of_value(const F& c) {
  auto sort = c.sort();
  return sort.has_value() ? eq_of_sort(*sort) : EQ;
}

/** The equality predicate suited to the variable declared in `decl` (an existential, possibly in a conjunction). */
template <class F>
CUDA NI Sig eq_of_decl(const F& decl) {
  if(decl.is(F::E)) {
    return eq_of_sort(battery::get<1>(decl.exists()));
  }
  else if(decl.is(F::Seq) && decl.sig() == AND && decl.seq().size() > 0) {
    return eq_of_decl(decl.seq(0));
  }
  return EQ;
}

namespace impl {
  /** The first variable or quantifier of `f`, in depth-first order. */
  template<class F>
  CUDA NI std::optional<F> first_var(const F& f) {
    switch(f.index()) {
      case F::E:
      case F::LV:
        return f;
      case F::Seq:
      case F::ESeq: {
        const auto& children = children_of(f);
        for(int i = 0; i < children.size(); ++i) {
          auto v = first_var(children[i]);
          if(v.has_value()) {
            return v;
          }
        }
        return {};
      }
      default: return {};
    }
  }

  template<class F>
  CUDA NI int num_vars_in_seq(const F& f) {
    const auto& children = children_of(f);
    int total = 0;
    for(int i = 0; i < children.size(); ++i) {
      total += num_vars(children[i]);
    }
    return total;
  }

  template<class F>
  CUDA NI int num_qf_vars(const F& f);

  template<class F>
  CUDA NI int num_qf_vars_in_seq(const F& f) {
    const auto& children = children_of(f);
    int total = 0;
    for(int i = 0; i < children.size(); ++i) {
      total += num_qf_vars(children[i]);
    }
    return total;
  }

  template<class F>
  CUDA NI int num_qf_vars(const F& f) {
    switch(f.index()) {
      case F::E: return 1;
      case F::Seq:
      case F::ESeq: return num_qf_vars_in_seq(f);
      default: return 0;
    }
  }

  template<class F>
  CUDA NI bool has_n_vars_in_seq(const F& f, int nvars, int& count);

  /** \return `true` if `num_vars(f) == nvars`, `false` otherwise. */
  template<class F>
  CUDA NI bool has_n_vars(const F& f, int nvars, int& count) {
    switch(f.index()) {
      case F::E:
      case F::LV:
        return ++count == nvars;
      case F::Seq:
      case F::ESeq: return has_n_vars_in_seq(f, nvars, count);
      default: return count == nvars;
    }
  }

  template<class F>
  CUDA NI bool has_n_vars_in_seq(const F& f, int nvars, int& count) {
    const auto& children = children_of(f);
    for(int i = 0; i < children.size(); ++i) {
      has_n_vars(children[i], nvars, count);
      if(count > nvars) {
        return false;
      }
    }
    return count == nvars;
  }
}

/** \return The first variable or quantifier occurring in the formula (in depth-first order), or the formula itself if it does not contain a variable. */
template<class F>
CUDA F var_in(const F& f) {
  auto v = impl::first_var(f);
  return v.has_value() ? *v : f;
}

/** \return The number of variables occurring in the formula `F` including existential quantifiers and logical variables.
 * Each occurrence of a variable is added up (duplicates are counted). */
template<class F>
CUDA NI int num_vars(const F& f)
{
  switch(f.index()) {
    case F::E:
    case F::LV:
      return 1;
    case F::Seq:
    case F::ESeq: return impl::num_vars_in_seq(f);
    default: return 0;
  }
}

/** \return The number of existential quantifiers. */
template<class F>
CUDA size_t num_quantified_vars(const F& f) {
  return impl::num_qf_vars(f);
}

/** \return `true` if `num_vars(f) == 1`, `false` otherwise. */
template<class F>
CUDA NI bool has_one_var(const F& f)
{
  int count = 0;
  return impl::has_n_vars(f, 1, count);
}


template<class F>
CUDA size_t num_constraints(const F& f)
{
  switch(f.index()) {
    case F::E: return 0;
    case F::Seq: {
      if(f.sig() == AND) {
        int total = 0;
        for(int i = 0; i < f.seq().size(); ++i) {
          total += num_constraints(f.seq(i));
        }
        return total;
      }
    }
    default: return 1;
  }
}

/** We ignore all constraints not in ternary form. */
template <class F>
CUDA size_t num_tcn_constraints(const F& f)
{
  if(is_tnf(f)) {
    return 1;
  }
  switch(f.index()) {
    case F::Seq: {
      if(f.sig() == AND) {
        int total = 0;
        for(int i = 0; i < f.seq().size(); ++i) {
          total += num_tcn_constraints(f.seq(i));
        }
        return total;
      }
    }
    default: return 0;
  }
}

template <class F>
CUDA NI std::optional<F> negate(const F& f);

/** not(f1 \/ ... \/ fn) --> not(f1) /\ ... /\ not(fn)
    not(f1 /\ ... /\ fn) --> not(f1) \/ ... \/ not(fn) */
template <class F>
CUDA NI std::optional<F> de_morgan_law(Sig sig_neg, const F& f) {
  auto seq = f.seq();
  typename F::Sequence neg_seq(seq.size());
  for(int i = 0; i < f.seq().size(); ++i) {
    auto neg_i = negate(seq[i]);
    if(neg_i.has_value()) {
      neg_seq[i] = *neg_i;
    }
    else {
      return {};
    }
  }
  return F::make_nary(sig_neg, neg_seq);
}

/** Negation of a total order comparison over integers, real numbers or of a polymorphic comparison, e.g., `ZLEQ` is negated into `ZGT`. */
CUDA inline Sig negate_arithmetic_comparison(Sig sig) {
  switch(sig) {
    case ZEQ: return ZNEQ;
    case ZNEQ: return ZEQ;
    case ZLEQ: return ZGT;
    case ZGEQ: return ZLT;
    case ZLT: return ZGEQ;
    case ZGT: return ZLEQ;
    case REQ: return RNEQ;
    case RNEQ: return REQ;
    case RLEQ: return RGT;
    case RGEQ: return RLT;
    case RLT: return RGEQ;
    case RGT: return RLEQ;
    case EQ: return NEQ;
    case NEQ: return EQ;
    case LEQ: return GT;
    case GEQ: return LT;
    case LT: return GEQ;
    case GT: return LEQ;
    default: assert(0); return sig;
  }
}

template <class F>
CUDA NI std::optional<F> negate_eq(const F& f) {
  assert(f.is_binary() && (f.sig() == ZEQ || f.sig() == REQ || f.sig() == EQ));
  if(f.seq(0).is(F::B)) {
    auto b = f.seq(0);
    b.b() = !b.b();
    return F::make_binary(b, f.sig(), f.seq(1), f.seq().get_allocator());
  }
  else if(f.seq(1).is(F::B)) {
    auto b = f.seq(1);
    b.b() = !b.b();
    return F::make_binary(f.seq(0), f.sig(), b, f.seq().get_allocator());
  }
  return F::make_nary(negate_arithmetic_comparison(f.sig()), f.seq());
}

template <class F>
CUDA NI std::optional<F> negate(const F& f) {
  if(f.is_true()) {
    return F::make_false();
  }
  else if(f.is_false()) {
    return F::make_true();
  }
  else if(f.is_variable()) {
    return F::make_unary(NOT, f);
  }
  else if(f.is(F::Seq)) {
    Sig neg_sig;
    switch(f.sig()) {
      case NOT: return f.seq(0);
      case ZEQ:
      case REQ:
      case EQ: return negate_eq(f);
      // Total order predicates can be reversed.
      case ZNEQ: case ZLEQ: case ZGEQ: case ZLT: case ZGT:
      case RNEQ: case RLEQ: case RGEQ: case RLT: case RGT:
      case NEQ: case LEQ: case GEQ: case LT: case GT:
        neg_sig = negate_arithmetic_comparison(f.sig()); break;
      // Partial order predicates cannot simply be reversed.
      case SUBSET:
      case SUBSETEQ:
      case SUPSET:
      case SUPSETEQ:
      case IN:
        return F::make_unary(NOT, f);
      case AND:
        return de_morgan_law(OR, f);
      case OR:
        return de_morgan_law(AND, f);
      default:
        return {};
    }
    return F::make_nary(neg_sig, f.seq());
  }
  return {};
}

/** True for the integer and real comparisons <=, <, >, >=, =, != */
template <class F>
CUDA NI bool is_arithmetic_comparison(const F& f) {
  return f.is(F::Seq) && is_arithmetic_comparison(f.sig());
}

/** True for the polymorphic operators =, != and the operators subset, subseteq, supset, supseteq */
template <class F>
CUDA NI bool is_set_comparison(const F& f) {
 if(f.is(F::Seq)) {
    switch(f.sig()) {
      case EQ:
      case NEQ:
      case SUBSET:
      case SUBSETEQ:
      case SUPSET:
      case SUPSETEQ:
        return true;
      default: break;
    }
  }
  return false;
}

/** True for the (integer, real and polymorphic) operators <=, <, >, >=, =, != and for subset, subseteq, supset, supseteq */
template <class F>
CUDA NI bool is_comparison(const F& f) {
  if(f.is(F::Seq)) {
    if(is_arithmetic_comparison(f.sig()) || is_polymorphic_comparison(f.sig())) {
      return true;
    }
    switch(f.sig()) {
      case SUBSET:
      case SUBSETEQ:
      case SUPSET:
      case SUPSETEQ:
        return true;
      default: break;
    }
  }
  return false;
}

/** Returns the converse of a comparison operator (see `is_comparison`). */
CUDA NI inline Sig converse_comparison(Sig sig) {
  switch(sig) {
    case ZLEQ: return ZGEQ;
    case ZGEQ: return ZLEQ;
    case ZGT: return ZLT;
    case ZLT: return ZGT;
    case ZEQ: return sig;
    case ZNEQ: return sig;
    case RLEQ: return RGEQ;
    case RGEQ: return RLEQ;
    case RGT: return RLT;
    case RLT: return RGT;
    case REQ: return sig;
    case RNEQ: return sig;
    case LEQ: return GEQ;
    case GEQ: return LEQ;
    case GT: return LT;
    case LT: return GT;
    case EQ: return sig;
    case NEQ: return sig;
    case SUBSET: return SUPSET;
    case SUBSETEQ: return SUPSETEQ;
    case SUPSET: return SUBSET;
    case SUPSETEQ: return SUBSETEQ;
    default:
      assert(false); // converse not supported for all operators.
      break;
  }
  return sig;
}

namespace impl {
  template <class F>
  CUDA bool is_bz(const F& f) {
    return f.is(F::Z) || f.is(F::B);
  }

  template <class F>
  CUDA bool is_binary_bz(const typename F::Sequence& seq) {
    return seq.size() == 2 && is_bz(seq[0]) && is_bz(seq[1]);
  }

  template <class F>
  CUDA bool is_binary_z(const typename F::Sequence& seq) {
    return seq.size() == 2 && seq[0].is(F::Z) && seq[1].is(F::Z);
  }

  /** Evaluate the function or predicate `sig` on the sequence of constants `seq`.
   * It only works on Boolean and integers constants (and integer symbols) for now.
   */
  template <class F>
  CUDA F eval_seq(Sig sig, const typename F::Sequence& seq) {
    switch(sig) {
      case AND: {
        typename F::Sequence residual;
        for(int i = 0; i < seq.size(); ++i) {
          if(seq[i].is_false()) {
            return F::make_false();
          }
          else if(!seq[i].is_true()) {
            residual.push_back(seq[i]);
          }
        }
        if(residual.size() == 0) {
          return F::make_true();
        }
        else if(residual.size() == 1) {
          return residual[0];
        }
        else {
          return F::make_nary(AND, std::move(residual));
        }
      }
      case OR: {
        typename F::Sequence residual;
        for(int i = 0; i < seq.size(); ++i) {
          if(seq[i].is_true()) {
            return F::make_true();
          }
          else if(!seq[i].is_false()) {
            residual.push_back(seq[i]);
          }
        }
        if(residual.size() == 0) {
          return F::make_false();
        }
        else if(residual.size() == 1) {
          return residual[0];
        }
        else {
          return F::make_nary(OR, std::move(residual));
        }
      }
      case IMPLY: {
        if(is_binary_bz<F>(seq)) {
          return seq[0].is_false() || seq[1].is_true() ? F::make_true() : F::make_false();
        }
        else if(seq.size() == 2) {
          if(seq[0].is_true()) { return seq[1]; }
          else if(seq[0].is_false()) { return F::make_true(); }
          else if(seq[1].is_true()) { return F::make_true(); }
          else if(seq[1].is_false()) {
            auto r = negate(seq[0]);
            if(r.has_value()) {
              return r.value();
            }
          }
        }
        break;
      }
      case EQUIV: {
        if(is_binary_bz<F>(seq)) {
          return (seq[0].is_true() == seq[1].is_true()) ? F::make_true() : F::make_false();
        }
        else if(seq.size() == 2) {
          if(seq[0].is_true()) { return seq[1]; }
          else if(seq[0].is_false()) { return F::make_unary(NOT, seq[1]); }
          else if(seq[1].is_true()) { return seq[0]; }
          else if(seq[1].is_false()) { return F::make_unary(NOT, seq[0]); }
        }
        break;
      }
      case NOT: {
        if(seq.size() == 1 && is_bz(seq[0])) {
          return seq[0].is_true() ? F::make_false() : F::make_true();
        }
        if(seq.size() == 1 && seq[0].is_unary() && seq[0].sig() == NOT) {
          return seq[0].seq(0);
        }
        break;
      }
      case XOR: {
        if(is_binary_bz<F>(seq)) {
          return (seq[0].is_true() != seq[1].is_true()) ? F::make_true() : F::make_false();
        }
        break;
      }
      case ITE: {
        if(seq.size() == 3 && is_bz(seq[0])) {
          return seq[0].is_true() ? seq[1] : seq[2];
        }
        break;
      }
      case ZEQ:
      case REQ:
      case EQ: {
        if(seq.size() == 2 && seq[0].is_constant() && seq[1].is_constant()) {
          return seq[0] == seq[1] ? F::make_true() : F::make_false();
        }
        // We detect a common pattern for equalities: x + (-y) == 0
        if(sig == ZEQ && seq.size() == 2 && seq[0].is_binary() &&
           seq[1].is(F::Z) && seq[1].z() == 0 &&
           seq[0].sig() == ZADD &&
           seq[0].seq(1).is_unary() && seq[0].seq(1).sig() == ZNEG && seq[0].seq(1).seq(0).is_variable() &&
           seq[0].seq(0).is_variable())
        {
          return F::make_binary(seq[0].seq(0), ZEQ, seq[0].seq(1).seq(0));
        }
        break;
      }
      case RNEQ:
      case NEQ: {
        if(seq.size() == 2 && seq[0].is_constant() && seq[1].is_constant()) {
          return seq[0] != seq[1] ? F::make_true() : F::make_false();
        }
        break;
      }
      case ZNEQ: {
        if(seq.size() == 2 && seq[0].is_constant() && seq[1].is_constant()) {
          return seq[0] != seq[1] ? F::make_true() : F::make_false();
        }
        // We detect a common pattern for disequalities: x + (-y) != 0
        if(seq.size() == 2 && seq[0].is_binary() &&
           seq[1].is(F::Z) && seq[1].z() == 0 &&
           seq[0].sig() == ZADD &&
           seq[0].seq(1).is_unary() && seq[0].seq(1).sig() == ZNEG && seq[0].seq(1).seq(0).is_variable() &&
           seq[0].seq(0).is_variable())
        {
          return F::make_binary(seq[0].seq(0), ZNEQ, seq[0].seq(1).seq(0));
        }
        // Detect `x + k != k2` where `k` and `k2` are constants. It should be generalized.
        if(seq.size() == 2 && seq[0].is_binary() &&
           is_bz(seq[1]) &&
           seq[0].sig() == ZADD &&
           is_bz(seq[0].seq(1)))
        {
          return F::make_binary(seq[0].seq(0), ZNEQ, F::make_z(seq[1].to_z() - seq[0].seq(1).to_z()));
        }
        // k != -x --> -k != x
        if(seq.size() == 2 && is_bz(seq[0]) && seq[1].is_unary() && seq[1].sig() == ZNEG && seq[1].seq(0).is_variable()) {
          return F::make_binary(F::make_z(-seq[0].to_z()), ZNEQ, seq[1].seq(0));
        }
        // -x != k --> x != -k
        if(seq.size() == 2 && is_bz(seq[1]) && seq[0].is_unary() && seq[0].sig() == ZNEG && seq[0].seq(0).is_variable()) {
          return F::make_binary(seq[0].seq(0), ZNEQ, F::make_z(-seq[1].to_z()));
        }
        break;
      }
      case ZLT: {
        if(is_binary_z<F>(seq)) {
          return seq[0].z() < seq[1].z() ? F::make_true() : F::make_false();
        }
        break;
      }
      case ZLEQ: {
        if(is_binary_z<F>(seq)) {
          return seq[0].z() <= seq[1].z() ? F::make_true() : F::make_false();
        }
        break;
      }
      case ZGT: {
        if(is_binary_z<F>(seq)) {
          return seq[0].z() > seq[1].z() ? F::make_true() : F::make_false();
        }
        break;
      }
      case ZGEQ: {
        if(is_binary_z<F>(seq)) {
          return seq[0].z() >= seq[1].z() ? F::make_true() : F::make_false();
        }
        break;
      }
      case ZMIN: {
        if(is_binary_z<F>(seq)) {
          return F::make_z(battery::min(seq[0].z(), seq[1].z()));
        }
        break;
      }
      case ZMAX: {
        if(is_binary_z<F>(seq)) {
          return F::make_z(battery::max(seq[0].z(), seq[1].z()));
        }
        break;
      }
      case ZNEG: {
        if(seq.size() == 1 && is_bz(seq[0])) {
          return F::make_z(-seq[0].to_z());
        }
        if(seq.size() == 1 && seq[0].is_unary() && seq[0].sig() == ZNEG) {
          return seq[0].seq(0);
        }
        break;
      }
      case ZABS: {
        if(seq.size() == 1 && is_bz(seq[0])) {
          return F::make_z(abs(seq[0].to_z()));
        }
        break;
      }
      case ZADD: {
        typename F::Sequence residual;
        logic_int sum = 0;
        for(int i = 0; i < seq.size(); ++i) {
          if(is_bz(seq[i])) {
            sum += seq[i].to_z();
          }
          else {
            residual.push_back(seq[i]);
          }
        }
        if(residual.size() == 0) {
          return F::make_z(sum);
        }
        else {
          if(sum != 0) {
            residual.push_back(F::make_z(sum));
          }
          if(residual.size() == 1) {
            return residual[0];
          }
          else {
            return F::make_nary(ZADD, std::move(residual));
          }
        }
      }
      case ZMUL: {
        typename F::Sequence residual;
        logic_int prod = 1;
        for(int i = 0; i < seq.size(); ++i) {
          if(is_bz(seq[i])) {
            prod *= seq[i].to_z();
          }
          else {
            residual.push_back(seq[i]);
          }
        }
        if(residual.size() == 0) {
          return F::make_z(prod);
        }
        else {
          if(prod == 0) {
            return F::make_z(0);
          }
          else if(prod == -1 && residual.size() > 0) {
            residual[0] = F::make_unary(ZNEG, std::move(residual[0]));
          }
          else if(prod != 1) {
            residual.push_back(F::make_z(prod));
          }
          if(residual.size() == 1) {
            return residual[0];
          }
          else {
            return F::make_nary(ZMUL, std::move(residual));
          }
        }
      }
      case ZSUB: {
        if(is_binary_bz<F>(seq)) {
          return F::make_z(seq[0].to_z() - seq[1].to_z());
        }
        else if(seq.size() == 2 && is_bz(seq[1]) && seq[1].to_z() == 0) {
          return seq[0];
        }
        else if(seq.size() == 2 && is_bz(seq[0]) && seq[0].to_z() == 0) {
          return F::make_unary(ZNEG, seq[1]);
        }
        break;
      }
      case ZTDIV:
      case ZFDIV:
      case ZCDIV:
      case ZEDIV: {
        // A division by zero is undefined: it is not evaluated.
        if(is_binary_z<F>(seq) && seq[1].z() != 0) {
          switch(sig) {
            case ZTDIV: return F::make_z(battery::tdiv(seq[0].z(), seq[1].z()));
            case ZFDIV: return F::make_z(battery::fdiv(seq[0].z(), seq[1].z()));
            case ZCDIV: return F::make_z(battery::cdiv(seq[0].z(), seq[1].z()));
            case ZEDIV: return F::make_z(battery::ediv(seq[0].z(), seq[1].z()));
            default: assert(0); break;
          }
        }
        else if(seq.size() == 2 && is_bz(seq[0]) && seq[0].to_z() == 0) {
          return F::make_z(0);
        }
        else if(seq.size() == 2 && is_bz(seq[1]) && seq[1].to_z() == 1) {
          return seq[0];
        }
        break;
      }
      case ZTMOD: {
        if(is_binary_z<F>(seq) && seq[1].z() != 0) {
          return F::make_z(battery::tmod(seq[0].z(), seq[1].z()));
        }
        break;
      }
      case ZFMOD: {
        if(is_binary_z<F>(seq) && seq[1].z() != 0) {
          return F::make_z(battery::fmod(seq[0].z(), seq[1].z()));
        }
        break;
      }
      case ZCMOD: {
        if(is_binary_z<F>(seq) && seq[1].z() != 0) {
          return F::make_z(battery::cmod(seq[0].z(), seq[1].z()));
        }
        break;
      }
      case ZEMOD: {
        if(is_binary_z<F>(seq) && seq[1].z() != 0) {
          return F::make_z(battery::emod(seq[0].z(), seq[1].z()));
        }
        break;
      }
      case ZPOW: {
        if(is_binary_bz<F>(seq)) {
          return F::make_z(battery::ipow(seq[0].to_z(), seq[1].to_z()));
        }
        else if(seq.size() == 2 && is_bz(seq[1]) && seq[1].to_z() == 0) {
          return F::make_z(1);
        }
        break;
      }
      case BOOL2INT: {
        if(seq.size() == 1 && is_bz(seq[0])) {
          return F::make_z(seq[0].to_z() != 0 ? 1 : 0);
        }
        break;
      }
      case INT2BOOL: {
        if(seq.size() == 1 && is_bz(seq[0])) {
          return F::make_bool(seq[0].to_z() != 0);
        }
        break;
      }
      case IN: {
        if(seq.size() == 2 && is_bz(seq[0]) && seq[1].is(F::S)) {
          const auto& set = seq[1].s();
          logic_int left = seq[0].to_z();
          for(int i = 0; i < set.size(); ++i) {
            const auto& lb = battery::get<0>(set[i]);
            const auto& ub = battery::get<1>(set[i]);
            if(is_bz(lb) && is_bz(ub) && left >= lb.to_z() && left <= ub.to_z()) {
              return F::make_true();
            }
          }
          return F::make_false();
        }
        else if(seq.size() == 2 && seq[1].is(F::S) && seq[1].s().size() == 0) {
          return F::make_false();
        }
        break;
      }
    }
    return F::make_nary(sig, seq);
  }
}

template <class F>
CUDA NI F eval(const F& f) {
  switch(f.index()) {
    case F::Z: return f;
    case F::R: return f;
    case F::S: return f;
    case F::B: return f;
    case F::E: return f;
    case F::LV: return f;
    case F::Seq: {
      const auto& seq = f.seq();
      typename F::Sequence evaluated_seq(seq.get_allocator());
      for(int i = 0; i < seq.size(); ++i) {
        evaluated_seq.push_back(eval(seq[i]));
      }
      return impl::eval_seq<F>(f.sig(), evaluated_seq);
    }
    case F::ESeq: {
      auto eseq = f.eseq();
      typename F::Sequence evaluated_eseq(eseq.get_allocator());
      for(int i = 0; i < eseq.size(); ++i) {
        evaluated_eseq.push_back(eval(eseq[i]));
      }
      return F::make_nary(f.esig(), std::move(evaluated_eseq));
    }
    default: assert(false); return f;
  }
}

/** We do simple transformation on the formula to obtain a sort of normal form such that:
 * 1. For all c <op> t, where `c` is a constant and `t` a term, we transform it into t <converse-op> c, whenever <op> has a converse.
 * 2. For all t <op> v, where `v` is a variable and `t` a term (not a variable or constant), we transform it into v <converse-op> t, whenever <op> has a converse.
 * 3. Try to push NOT inside the formula (see `negate`).
 * 4. Transform `not x` into `x = 0`.
 * 5. Transform `x in {v}` into `x = v`.
 *
 * This avoids to repeat the same transformation in different abstract domains.
 *
 * To avoid traversing several times the formula, `normalize` also collect "extra logical" formulas (extended sequence and MINIMIZE/MAXIMIZE predicates).
*/
template <class F, class Alloc = battery::standard_allocator>
CUDA NI F normalize(const F& f, battery::vector<F, Alloc>& extra) {
  switch(f.index()) {
    case F::Z:
    case F::R:
    case F::S:
    case F::B:
    case F::E:
    case F::LV: {
      return f;
    }
    case F::ESeq: {
      extra.push_back(f);
      return f;
    }
    case F::Seq: {
      if(f.sig() == MINIMIZE || f.sig() == MAXIMIZE) {
        extra.push_back(f);
      }
      if(f.sig() == NOT) {
        assert(f.seq().size() == 1);
        if(f.seq(0).is_variable()) {
          return F::make_binary(f.seq(0), ZEQ, F::make_z(0));
        }
        F fi = normalize(f.seq(0));
        auto not_f = negate(fi);
        if(not_f.has_value() && *not_f != f) {
          return normalize(*not_f);
        }
        else {
          return F::make_unary(NOT, std::move(fi));
        }
      }
      if(f.is_binary() && is_comparison(f) && f.seq(0).is_constant()) {
        return F::make_binary(
          normalize(f.seq(1)), converse_comparison(f.sig()), f.seq(0),
          f.seq().get_allocator());
      }
      else if(f.is_binary() && is_comparison(f) && !f.seq(0).is_variable() && f.seq(1).is_variable()) {
        return F::make_binary(
          f.seq(1), converse_comparison(f.sig()), normalize(f.seq(0)),
          f.seq().get_allocator());
      }
      /** x in {v} --> x = v */
      else if(f.is_binary() && f.sig() == IN && f.seq(1).is(F::S) && f.seq(1).s().size() == 1 && battery::get<0>(f.seq(1).s()[0]) == battery::get<1>(f.seq(1).s()[0])) {
        return F::make_binary(f.seq(0), instantiate_op(EQ, battery::get<0>(f.seq(1).s()[0])), battery::get<0>(f.seq(1).s()[0]));
      }
      else {
        typename F::Sequence normalized_seq(f.seq().get_allocator());
        for(int i = 0; i < f.seq().size(); ++i) {
          normalized_seq.push_back(f.sig() == AND ? normalize(f.seq(i), extra) : normalize(f.seq(i)));
        }
        return F::make_nary(f.sig(), std::move(normalized_seq), true);
      }
    }
    default: assert(false); return f;
  }
}

template <class F>
CUDA NI F normalize(const F& f) {
  battery::vector<F, battery::standard_allocator> extra;
  return normalize(f, extra);
}

namespace impl {
/** Given an interval occuring in a set (LogicSet), we decompose it as a formula. */
template <class F>
CUDA F itv_to_formula(const F& f, const battery::tuple<F, F>& itv, const typename F::allocator_type& alloc = typename F::allocator_type()) {
  const auto& [l, u] = itv;
  if(l == u) {
    return F::make_binary(f, instantiate_op(EQ, l), l, alloc);
  }
  else {
    // An interval of sets is an interval of the inclusion order.
    Sig geq_sig = l.is(F::S) ? SUPSETEQ : instantiate_op(GEQ, l);
    Sig leq_sig = l.is(F::S) ? SUBSETEQ : instantiate_op(LEQ, l);
    return
      F::make_binary(
        F::make_binary(f, geq_sig, l, alloc),
        AND,
        F::make_binary(f, leq_sig, u, alloc),
        alloc);
  }
}
}

/** Given a constraint of the form `t in S` where S is a set of intervals {[l1,u1],..,[lN,uN]}, create a disjunction where each term represents interval. */
template <class F>
CUDA F decompose_in_constraint(const F& f, const typename F::allocator_type& alloc = typename F::allocator_type()) {
  if(f.is_binary() && f.sig() == IN && f.seq(1).is(F::S)) {
    const auto& set = f.seq(1).s();
    if(set.size() == 1) {
      return impl::itv_to_formula(f.seq(0), set[0], alloc);
    }
    else {
      typename F::Sequence disjunction(alloc);
      disjunction.reserve(set.size());
      for(size_t i = 0; i < set.size(); ++i) {
        disjunction.push_back(impl::itv_to_formula(f.seq(0), set[i], alloc));
      }
      return F::make_nary(OR, std::move(disjunction));
    }
  }
  return f;
}

// Decompose `t != u` into a disjunction `t < u \/ t > u` (for integer, real and polymorphic disequalities).
template <class F>
CUDA F decompose_arith_neq_constraint(const F& f, const typename F::allocator_type& alloc = typename F::allocator_type()) {
  if(f.is_binary() && (f.sig() == ZNEQ || f.sig() == RNEQ || f.sig() == NEQ)) {
    Sig lt = f.sig() == ZNEQ ? ZLT : (f.sig() == RNEQ ? RLT : LT);
    Sig gt = f.sig() == ZNEQ ? ZGT : (f.sig() == RNEQ ? RGT : GT);
    return F::make_binary(
      F::make_binary(f.seq(0), lt, f.seq(1), alloc),
      OR,
      F::make_binary(f.seq(0), gt, f.seq(1), alloc),
      alloc);
  }
  return f;
}

template <class F>
std::optional<SymID> find_maximize_var(const F& f) {
  if(f.is(F::Seq)) {
    if(f.sig() == Sig::MAXIMIZE && f.seq(0).is(F::LV)) {
      return {f.seq(0).lv()};
    }
    else if(f.sig() == Sig::AND) {
      for(int i = 0; i < f.seq().size(); ++i) {
        auto res = find_maximize_var(f.seq(i));
        if(res.has_value()) {
          return res;
        }
      }
    }
  }
  return std::nullopt;
}

template <class F>
std::optional<typename F::Existential> find_existential_of(const F& f, const SymID& var) {
  if(f.is(F::E)) {
    if(battery::get<0>(f.exists()) == var) {
      return {f.exists()};
    }
  }
  else if(f.is(F::Seq) && f.sig() == Sig::AND) {
    for(int i = 0; i < f.seq().size(); ++i) {
      auto res = find_existential_of(f.seq(i), var);
      if(res.has_value()) {
        return res;
      }
    }
  }
  return std::nullopt;
}

struct PairHash {
  template <class T1, class T2>
  std::size_t operator()(const std::pair<T1, T2>& p) const {
    auto h1 = std::hash<T1>{}(p.first);
    auto h2 = std::hash<T2>{}(p.second);
    return h1 ^ (h2 << 1);
  }
};

// Those statistics ignore top-level conjunctions and top-level unary constraints.
struct FormulaStatistics {
  // Count all the function and predicate symbols occuring in the formula.
  std::unordered_map<Sig, size_t> ops;
  // Count all the predicate symbols occuring in the formula in a non-conjective logical context (e.g., below a NOT, OR, IMPLY, EQUIV).
  std::unordered_map<Sig, size_t> reified_predicates;
  // The number of occurrences of each logical variable in the formula. It is useful to compute `histogram_vars_degree`.
  std::unordered_map<SymID, size_t> vars_occurrences;
  // histogram_vars_degree[var_degree] = number of variables with degree var_degree in the formula.
  // Repetition of variables in the same constraints are counted.
  std::unordered_map<size_t, size_t> histogram_vars_degree;
  // histogram_constraints_degree[(predicate_symbol, constraint_degree)] = number of constraints of symbol predicate_symbol with degree constraint_degree in the formula.
  std::unordered_map<std::pair<Sig, size_t>, size_t, PairHash> histogram_contraints_degree;

  size_t num_vars = 0;
  size_t num_cons = 0;
  size_t num_var_occurrences = 0;

  FormulaStatistics() = default;
};

template <class F>
size_t analyze_formula(const F& f, FormulaStatistics& stats, bool reified_context) {
  switch(f.index()) {
    case F::Z:
    case F::R:
    case F::S:
    case F::B:
    case F::ESeq: return 0;
    case F::E: {
      stats.num_vars++;
      return 0;
    }
    case F::LV: {
      stats.vars_occurrences[f.lv()] += 1;
      return 1;
    }
    case F::Seq: {
      if(!reified_context) {
        if(f.sig() == AND) {
          size_t occ_vars = 0;
          for(size_t i = 0; i < f.seq().size(); ++i) {
            occ_vars += analyze_formula(f.seq(i), stats, reified_context);
          }
          return occ_vars;
        }
        // We ignore top-level unary constraints.
        else if(has_one_var(f)) {
          return 0;
        }
      }
      if(!reified_context) {
        stats.num_cons++;
      }
      size_t occ_vars = 0;
      for(size_t i = 0; i < f.seq().size(); ++i) {
        occ_vars += analyze_formula(f.seq(i), stats, true);
      }
      stats.ops[f.sig()] += (f.sig() != ITE && f.seq().size() > 2) ? f.seq().size() - 1 : 1;
      if(reified_context && is_predicate(f.sig())) {
        stats.reified_predicates[f.sig()] += 1;
      }
      stats.histogram_contraints_degree[{f.sig(), occ_vars}] += 1;
      return occ_vars;
    }
    default: return 0;
  }
}

template <class F>
FormulaStatistics analyze_formula(const F& f) {
  FormulaStatistics stats;
  stats.num_var_occurrences = analyze_formula(f, stats, false);
  for(const auto& [var, occ] : stats.vars_occurrences) {
    stats.histogram_vars_degree[occ] += 1;
  }
  return stats;
}


/* --- Construction on a `FormulaArena` ---
 * The following functions build their result in a `FormulaArena`, and give the same results as their `TFormula` counterparts above.
 * A node is rebuilt only when one of its children changed or a simplification applies: on a formula already simplified, they allocate nothing.
 * The stages `eval(arena)` and `normalize(arena, extra)` rewrite the roots of the arena in place (see `FormulaArena`). */

namespace impl {
  /** `sig(cs)`, reusing `original` (if valid) when it is already this node. */
  template <class Alloc>
  Ref make_or_reuse(FormulaArena<Alloc>& arena, Sig sig, battery::span<const Ref> cs, std::optional<Ref> original) {
    if(original.has_value() && arena.is_app_of(*original, sig)) {
      auto oc = arena.children(*original);
      bool same = oc.size() == cs.size();
      for(size_t i = 0; same && i < cs.size(); ++i) {
        same = oc[i] == cs[i];
      }
      bool merges = false;
      if(same && is_associative(sig)) {
        for(size_t i = 0; i < cs.size() && !merges; ++i) {
          merges = arena.is_app_of(cs[i], sig);
        }
      }
      if(same && !merges) {
        return *original;
      }
    }
    return arena.make(sig, cs);
  }

  template <class Alloc>
  Ref make_or_reuse(FormulaArena<Alloc>& arena, Sig sig, const battery::vector<Ref, Alloc>& cs, std::optional<Ref> original) {
    return make_or_reuse(arena, sig, battery::span<const Ref>(cs.data(), cs.size()), original);
  }

  template <class Alloc>
  battery::vector<Ref, Alloc> copy_children(const FormulaArena<Alloc>& arena, Ref r) {
    auto cs = arena.children(r);
    battery::vector<Ref, Alloc> res(arena.get_allocator());
    res.reserve(cs.size());
    for(size_t i = 0; i < cs.size(); ++i) {
      res.push_back(cs[i]);
    }
    return res;
  }

  template <class Alloc>
  bool is_bz(const FormulaArena<Alloc>& arena, Ref r) {
    return r.is_bool() || arena.is_int(r);
  }

  template <class Alloc>
  logic_int to_z(const FormulaArena<Alloc>& arena, Ref r) {
    return r.is_bool() ? (r.boolean() ? 1 : 0) : arena.int_value(r);
  }

  template <class Alloc>
  bool is_constant(const FormulaArena<Alloc>& arena, Ref r) {
    return r.is_bool() || arena.is_int(r) || arena.is_real(r) || arena.is_set(r);
  }

  template <class Alloc>
  bool is_true(const FormulaArena<Alloc>& arena, Ref r) {
    return (r.is_bool() && r.boolean()) || (arena.is_int(r) && arena.int_value(r) != 0);
  }

  template <class Alloc>
  bool is_false(const FormulaArena<Alloc>& arena, Ref r) {
    return (r.is_bool() && !r.boolean()) || (arena.is_int(r) && arena.int_value(r) == 0);
  }

  template <class Alloc>
  bool is_app_n(const FormulaArena<Alloc>& arena, Ref r, Sig sig, size_t n) {
    return arena.is_app_of(r, sig) && arena.arity(r) == n;
  }

  template <class Alloc>
  bool is_binary_bz(const FormulaArena<Alloc>& arena, battery::span<const Ref> cs) {
    return cs.size() == 2 && is_bz(arena, cs[0]) && is_bz(arena, cs[1]);
  }

  template <class Alloc>
  bool is_binary_z(const FormulaArena<Alloc>& arena, battery::span<const Ref> cs) {
    return cs.size() == 2 && arena.is_int(cs[0]) && arena.is_int(cs[1]);
  }
}

/** `v <sig> z` */
template <class Alloc>
Ref make_v_op_z(FormulaArena<Alloc>& arena, SymID v, Sig sig, logic_int z) {
  return arena.make(sig, {Ref::var(v), arena.make_int(z)});
}

template <class Alloc>
std::optional<Ref> negate(FormulaArena<Alloc>& arena, Ref f);

/** not(f1 \/ ... \/ fn) --> not(f1) /\ ... /\ not(fn), and dually. */
template <class Alloc>
std::optional<Ref> de_morgan_law(FormulaArena<Alloc>& arena, Sig sig_neg, Ref f) {
  size_t n = arena.arity(f);
  battery::vector<Ref, Alloc> negs(arena.get_allocator());
  negs.reserve(n);
  for(size_t i = 0; i < n; ++i) {
    auto neg_i = negate(arena, arena.child(f, i));
    if(!neg_i.has_value()) {
      return {};
    }
    negs.push_back(*neg_i);
  }
  return arena.make(sig_neg, battery::span<const Ref>(negs.data(), negs.size()));
}

template <class Alloc>
std::optional<Ref> negate_eq(FormulaArena<Alloc>& arena, Ref f) {
  assert(arena.arity(f) == 2);
  Sig sig = sig_of(arena.op(f));
  Ref l = arena.child(f, 0);
  Ref r = arena.child(f, 1);
  if(l.is_bool()) {
    return arena.make(sig, {Ref::boolean(!l.boolean()), r});
  }
  else if(r.is_bool()) {
    return arena.make(sig, {l, Ref::boolean(!r.boolean())});
  }
  return arena.make(negate_arithmetic_comparison(sig), {l, r});
}

template <class Alloc>
std::optional<Ref> negate(FormulaArena<Alloc>& arena, Ref f) {
  if(impl::is_true(arena, f)) {
    return Ref::boolean(false);
  }
  else if(impl::is_false(arena, f)) {
    return Ref::boolean(true);
  }
  else if(f.is_var()) {
    return arena.make(NOT, {f});
  }
  else if(arena.is_app(f) && is_builtin(arena.op(f))) {
    Sig sig = sig_of(arena.op(f));
    switch(sig) {
      case NOT: return arena.child(f, 0);
      case ZEQ:
      case REQ:
      case EQ: return negate_eq(arena, f);
      case ZNEQ: case ZLEQ: case ZGEQ: case ZLT: case ZGT:
      case RNEQ: case RLEQ: case RGEQ: case RLT: case RGT:
      case NEQ: case LEQ: case GEQ: case LT: case GT: {
        auto cs = impl::copy_children(arena, f);
        return arena.make(negate_arithmetic_comparison(sig), battery::span<const Ref>(cs.data(), cs.size()));
      }
      case SUBSET:
      case SUBSETEQ:
      case SUPSET:
      case SUPSETEQ:
      case IN:
        return arena.make(NOT, {f});
      case AND:
        return de_morgan_law(arena, OR, f);
      case OR:
        return de_morgan_law(arena, AND, f);
      default:
        return {};
    }
  }
  return {};
}

namespace impl {
  /** Evaluate the built-in symbol `sig` on its (evaluated) children `cs` (see `eval_seq` on `TFormula`). `original` is the node `sig(cs)` if it already exists. */
  template <class Alloc>
  Ref eval_seq(FormulaArena<Alloc>& arena, Sig sig, const battery::vector<Ref, Alloc>& csv, std::optional<Ref> original) {
    battery::span<const Ref> seq(csv.data(), csv.size());
    auto mk_z = [&](logic_int v) { return arena.make_int(v); };
    auto t = [](bool b) { return Ref::boolean(b); };
    auto reuse_residual = [&](Sig s, const battery::vector<Ref, Alloc>& residual) {
      return make_or_reuse(arena, s, residual, original);
    };
    switch(sig) {
      case AND:
      case OR: {
        bool is_and = sig == AND;
        battery::vector<Ref, Alloc> residual(arena.get_allocator());
        for(size_t i = 0; i < seq.size(); ++i) {
          if(is_and ? is_false(arena, seq[i]) : is_true(arena, seq[i])) {
            return t(!is_and);
          }
          else if(!(is_and ? is_true(arena, seq[i]) : is_false(arena, seq[i]))) {
            residual.push_back(seq[i]);
          }
        }
        if(residual.size() == 0) { return t(is_and); }
        else if(residual.size() == 1) { return residual[0]; }
        else { return reuse_residual(sig, residual); }
      }
      case IMPLY: {
        if(is_binary_bz(arena, seq)) {
          return t(is_false(arena, seq[0]) || is_true(arena, seq[1]));
        }
        else if(seq.size() == 2) {
          if(is_true(arena, seq[0])) { return seq[1]; }
          else if(is_false(arena, seq[0])) { return t(true); }
          else if(is_true(arena, seq[1])) { return t(true); }
          else if(is_false(arena, seq[1])) {
            auto r = negate(arena, seq[0]);
            if(r.has_value()) {
              return *r;
            }
          }
        }
        break;
      }
      case EQUIV: {
        if(is_binary_bz(arena, seq)) {
          return t(is_true(arena, seq[0]) == is_true(arena, seq[1]));
        }
        else if(seq.size() == 2) {
          if(is_true(arena, seq[0])) { return seq[1]; }
          else if(is_false(arena, seq[0])) { return arena.make(NOT, {seq[1]}); }
          else if(is_true(arena, seq[1])) { return seq[0]; }
          else if(is_false(arena, seq[1])) { return arena.make(NOT, {seq[0]}); }
        }
        break;
      }
      case NOT: {
        if(seq.size() == 1 && is_bz(arena, seq[0])) {
          return t(!is_true(arena, seq[0]));
        }
        if(seq.size() == 1 && is_app_n(arena, seq[0], NOT, 1)) {
          return arena.child(seq[0], 0);
        }
        break;
      }
      case XOR: {
        if(is_binary_bz(arena, seq)) {
          return t(is_true(arena, seq[0]) != is_true(arena, seq[1]));
        }
        break;
      }
      case ITE: {
        if(seq.size() == 3 && is_bz(arena, seq[0])) {
          return is_true(arena, seq[0]) ? seq[1] : seq[2];
        }
        break;
      }
      case ZEQ:
      case REQ:
      case EQ:
      case ZNEQ:
      case RNEQ:
      case NEQ: {
        bool eq = sig == ZEQ || sig == REQ || sig == EQ;
        if(seq.size() == 2 && is_constant(arena, seq[0]) && is_constant(arena, seq[1])) {
          return t(arena.equal(seq[0], seq[1]) == eq);
        }
        if(sig == ZEQ || sig == ZNEQ) {
          // x + (-y) == 0  -->  x == y, and the same for `!=`.
          if(seq.size() == 2 && is_app_n(arena, seq[0], ZADD, 2) && arena.is_int(seq[1]) && arena.int_value(seq[1]) == 0) {
            Ref x = arena.child(seq[0], 0);
            Ref ny = arena.child(seq[0], 1);
            if(x.is_var() && is_app_n(arena, ny, ZNEG, 1) && arena.child(ny, 0).is_var()) {
              return arena.make(sig, {x, arena.child(ny, 0)});
            }
          }
        }
        if(sig == ZNEQ) {
          // x + k != k2  -->  x != k2 - k
          if(seq.size() == 2 && is_app_n(arena, seq[0], ZADD, 2) && is_bz(arena, seq[1]) && is_bz(arena, arena.child(seq[0], 1))) {
            return arena.make(ZNEQ, {arena.child(seq[0], 0), mk_z(to_z(arena, seq[1]) - to_z(arena, arena.child(seq[0], 1)))});
          }
          // k != -x  -->  -k != x
          if(seq.size() == 2 && is_bz(arena, seq[0]) && is_app_n(arena, seq[1], ZNEG, 1) && arena.child(seq[1], 0).is_var()) {
            return arena.make(ZNEQ, {mk_z(-to_z(arena, seq[0])), arena.child(seq[1], 0)});
          }
          // -x != k  -->  x != -k
          if(seq.size() == 2 && is_bz(arena, seq[1]) && is_app_n(arena, seq[0], ZNEG, 1) && arena.child(seq[0], 0).is_var()) {
            return arena.make(ZNEQ, {arena.child(seq[0], 0), mk_z(-to_z(arena, seq[1]))});
          }
        }
        break;
      }
      case ZLT: if(is_binary_z(arena, seq)) { return t(arena.int_value(seq[0]) < arena.int_value(seq[1])); } break;
      case ZLEQ: if(is_binary_z(arena, seq)) { return t(arena.int_value(seq[0]) <= arena.int_value(seq[1])); } break;
      case ZGT: if(is_binary_z(arena, seq)) { return t(arena.int_value(seq[0]) > arena.int_value(seq[1])); } break;
      case ZGEQ: if(is_binary_z(arena, seq)) { return t(arena.int_value(seq[0]) >= arena.int_value(seq[1])); } break;
      case ZMIN: if(is_binary_z(arena, seq)) { return mk_z(battery::min(arena.int_value(seq[0]), arena.int_value(seq[1]))); } break;
      case ZMAX: if(is_binary_z(arena, seq)) { return mk_z(battery::max(arena.int_value(seq[0]), arena.int_value(seq[1]))); } break;
      case ZNEG: {
        if(seq.size() == 1 && is_bz(arena, seq[0])) {
          return mk_z(-to_z(arena, seq[0]));
        }
        if(seq.size() == 1 && is_app_n(arena, seq[0], ZNEG, 1)) {
          return arena.child(seq[0], 0);
        }
        break;
      }
      case ZABS: if(seq.size() == 1 && is_bz(arena, seq[0])) { return mk_z(abs(to_z(arena, seq[0]))); } break;
      case ZADD:
      case ZMUL: {
        bool add = sig == ZADD;
        battery::vector<Ref, Alloc> residual(arena.get_allocator());
        logic_int acc = add ? 0 : 1;
        for(size_t i = 0; i < seq.size(); ++i) {
          if(is_bz(arena, seq[i])) {
            acc = add ? acc + to_z(arena, seq[i]) : acc * to_z(arena, seq[i]);
          }
          else {
            residual.push_back(seq[i]);
          }
        }
        if(residual.size() == 0) {
          return mk_z(acc);
        }
        if(add) {
          if(acc != 0) { residual.push_back(mk_z(acc)); }
        }
        else {
          if(acc == 0) { return mk_z(0); }
          else if(acc == -1) { residual[0] = arena.make(ZNEG, {residual[0]}); }
          else if(acc != 1) { residual.push_back(mk_z(acc)); }
        }
        if(residual.size() == 1) {
          return residual[0];
        }
        // The constants are folded at the end: the original node is reused if it already had this shape (e.g. `x + 3`).
        return make_or_reuse(arena, sig, residual, original);
      }
      case ZSUB: {
        if(is_binary_bz(arena, seq)) { return mk_z(to_z(arena, seq[0]) - to_z(arena, seq[1])); }
        else if(seq.size() == 2 && is_bz(arena, seq[1]) && to_z(arena, seq[1]) == 0) { return seq[0]; }
        else if(seq.size() == 2 && is_bz(arena, seq[0]) && to_z(arena, seq[0]) == 0) { return arena.make(ZNEG, {seq[1]}); }
        break;
      }
      case ZTDIV:
      case ZFDIV:
      case ZCDIV:
      case ZEDIV: {
        // A division by zero is undefined: it is not evaluated.
        if(is_binary_z(arena, seq) && arena.int_value(seq[1]) != 0) {
          logic_int a = arena.int_value(seq[0]);
          logic_int b = arena.int_value(seq[1]);
          switch(sig) {
            case ZTDIV: return mk_z(battery::tdiv(a, b));
            case ZFDIV: return mk_z(battery::fdiv(a, b));
            case ZCDIV: return mk_z(battery::cdiv(a, b));
            default: return mk_z(battery::ediv(a, b));
          }
        }
        else if(seq.size() == 2 && is_bz(arena, seq[0]) && to_z(arena, seq[0]) == 0) { return mk_z(0); }
        else if(seq.size() == 2 && is_bz(arena, seq[1]) && to_z(arena, seq[1]) == 1) { return seq[0]; }
        break;
      }
      case ZTMOD: if(is_binary_z(arena, seq) && arena.int_value(seq[1]) != 0) { return mk_z(battery::tmod(arena.int_value(seq[0]), arena.int_value(seq[1]))); } break;
      case ZFMOD: if(is_binary_z(arena, seq) && arena.int_value(seq[1]) != 0) { return mk_z(battery::fmod(arena.int_value(seq[0]), arena.int_value(seq[1]))); } break;
      case ZCMOD: if(is_binary_z(arena, seq) && arena.int_value(seq[1]) != 0) { return mk_z(battery::cmod(arena.int_value(seq[0]), arena.int_value(seq[1]))); } break;
      case ZEMOD: if(is_binary_z(arena, seq) && arena.int_value(seq[1]) != 0) { return mk_z(battery::emod(arena.int_value(seq[0]), arena.int_value(seq[1]))); } break;
      case ZPOW: {
        if(is_binary_bz(arena, seq)) { return mk_z(battery::ipow(to_z(arena, seq[0]), to_z(arena, seq[1]))); }
        else if(seq.size() == 2 && is_bz(arena, seq[1]) && to_z(arena, seq[1]) == 0) { return mk_z(1); }
        break;
      }
      case BOOL2INT: if(seq.size() == 1 && is_bz(arena, seq[0])) { return mk_z(to_z(arena, seq[0]) != 0 ? 1 : 0); } break;
      case INT2BOOL: if(seq.size() == 1 && is_bz(arena, seq[0])) { return t(to_z(arena, seq[0]) != 0); } break;
      case IN: {
        if(seq.size() == 2 && is_bz(arena, seq[0]) && arena.is_set(seq[1])) {
          logic_int left = to_z(arena, seq[0]);
          auto bounds = arena.children(seq[1]);
          for(size_t i = 0; i < bounds.size(); i += 2) {
            if(is_bz(arena, bounds[i]) && is_bz(arena, bounds[i+1]) && left >= to_z(arena, bounds[i]) && left <= to_z(arena, bounds[i+1])) {
              return t(true);
            }
          }
          return t(false);
        }
        else if(seq.size() == 2 && arena.is_set(seq[1]) && arena.arity(seq[1]) == 0) {
          return t(false);
        }
        break;
      }
      default: break;
    }
    return make_or_reuse(arena, sig, seq, original);
  }
}

/** Syntactic simplification of `f` (see `eval` on `TFormula`). */
template <class Alloc>
Ref eval(FormulaArena<Alloc>& arena, Ref f) {
  if(!arena.is_app(f)) {
    return f;
  }
  size_t n = arena.arity(f);
  battery::vector<Ref, Alloc> cs(arena.get_allocator());
  cs.reserve(n);
  bool changed = false;
  for(size_t i = 0; i < n; ++i) {
    Ref c = arena.child(f, i);
    Ref e = eval(arena, c);
    changed |= e != c;
    cs.push_back(e);
  }
  SymID op = arena.op(f);
  if(!is_builtin(op)) {
    return changed ? arena.make(op, battery::span<const Ref>(cs.data(), cs.size()), false) : f;
  }
  return impl::eval_seq(arena, sig_of(op), cs, changed ? std::optional<Ref>() : std::optional<Ref>(f));
}

namespace impl {
  /** Replace the roots by `rs`, where a `true` root is dropped, a `false` root makes the formula false, and a conjunction is split. */
  template <class Alloc>
  void set_roots_simplified(FormulaArena<Alloc>& arena, const battery::vector<Ref, Alloc>& rs) {
    arena.clear_roots();
    for(size_t i = 0; i < rs.size(); ++i) {
      if(is_false(arena, rs[i])) {
        arena.clear_roots();
        arena.push_root(Ref::boolean(false));
        return;
      }
    }
    for(size_t i = 0; i < rs.size(); ++i) {
      if(!is_true(arena, rs[i])) {
        arena.push_root(rs[i], true);
      }
    }
  }
}

/** The stage `eval`: simplify each root of `arena` in place. */
template <class Alloc>
void eval(FormulaArena<Alloc>& arena) {
  battery::vector<Ref, Alloc> rs(arena.get_allocator());
  auto roots = arena.roots();
  rs.reserve(roots.size());
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    rs.push_back(eval(arena, arena.roots()[i]));
  }
  impl::set_roots_simplified(arena, rs);
}

/** Normal form of `f` (see `normalize` on `TFormula`). The extra-logical formulas (extended symbols, `MINIMIZE`, `MAXIMIZE`) met at the top of the conjunctions are added to `extra`. */
template <class Alloc, class Alloc2>
Ref normalize(FormulaArena<Alloc>& arena, Ref f, battery::vector<Ref, Alloc2>& extra, bool collect = true) {
  if(!arena.is_app(f)) {
    return f;
  }
  SymID op = arena.op(f);
  if(!is_builtin(op)) {
    if(collect) { extra.push_back(f); }
    return f;
  }
  Sig sig = sig_of(op);
  if(collect && (sig == MINIMIZE || sig == MAXIMIZE)) {
    extra.push_back(f);
  }
  size_t n = arena.arity(f);
  if(sig == NOT) {
    assert(n == 1);
    Ref c = arena.child(f, 0);
    if(c.is_var()) {
      return arena.make(ZEQ, {c, arena.make_int(0)});
    }
    Ref fi = normalize(arena, c, extra, false);
    auto not_f = negate(arena, fi);
    if(not_f.has_value() && !arena.equal(*not_f, f)) {
      return normalize(arena, *not_f, extra, false);
    }
    return fi == c ? f : arena.make(NOT, {fi});
  }
  if(n == 2 && is_comparison(Term<Alloc>(arena, f)) && impl::is_constant(arena, arena.child(f, 0))) {
    Ref k = arena.child(f, 0);
    Ref r = normalize(arena, arena.child(f, 1), extra, false);
    return arena.make(converse_comparison(sig), {r, k});
  }
  else if(n == 2 && is_comparison(Term<Alloc>(arena, f)) && !arena.child(f, 0).is_var() && arena.child(f, 1).is_var()) {
    Ref v = arena.child(f, 1);
    Ref l = normalize(arena, arena.child(f, 0), extra, false);
    return arena.make(converse_comparison(sig), {v, l});
  }
  else if(n == 2 && sig == IN && arena.is_set(arena.child(f, 1)) && arena.arity(arena.child(f, 1)) == 1
    && arena.equal(arena.child(arena.child(f, 1), 0), arena.child(arena.child(f, 1), 1)))
  {
    Ref x = arena.child(f, 0);
    Ref v = arena.child(arena.child(f, 1), 0);
    return arena.make(instantiate_op(EQ, Term<Alloc>(arena, v)), {x, v});
  }
  battery::vector<Ref, Alloc> cs(arena.get_allocator());
  cs.reserve(n);
  bool changed = false;
  for(size_t i = 0; i < n; ++i) {
    Ref c = arena.child(f, i);
    Ref r = normalize(arena, c, extra, collect && sig == AND);
    changed |= r != c;
    cs.push_back(r);
  }
  return impl::make_or_reuse(arena, sig, cs, changed ? std::optional<Ref>() : std::optional<Ref>(f));
}

/** The stage `normalize`: normalize each root of `arena` in place, and collect the extra-logical roots in `extra`. */
template <class Alloc, class Alloc2>
void normalize(FormulaArena<Alloc>& arena, battery::vector<Ref, Alloc2>& extra) {
  battery::vector<Ref, Alloc> rs(arena.get_allocator());
  rs.reserve(arena.roots().size());
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    rs.push_back(normalize(arena, arena.roots()[i], extra));
  }
  arena.clear_roots();
  for(size_t i = 0; i < rs.size(); ++i) {
    arena.push_root(rs[i], true);
  }
}

namespace impl {
  /** The interval `[l..u]` of a set as a constraint on `f`. */
  template <class Alloc>
  Ref itv_to_formula(FormulaArena<Alloc>& arena, Ref f, Ref l, Ref u) {
    if(arena.equal(l, u)) {
      return arena.make(instantiate_op(EQ, Term<Alloc>(arena, l)), {f, l});
    }
    Sig geq_sig = arena.is_set(l) ? SUPSETEQ : instantiate_op(GEQ, Term<Alloc>(arena, l));
    Sig leq_sig = arena.is_set(l) ? SUBSETEQ : instantiate_op(LEQ, Term<Alloc>(arena, l));
    Ref geq = arena.make(geq_sig, {f, l});
    Ref leq = arena.make(leq_sig, {f, u});
    return arena.make(AND, {geq, leq});
  }
}

/** `t in {[l1..u1], ..., [lN..uN]}` as a disjunction of interval constraints (see `decompose_in_constraint` on `TFormula`). */
template <class Alloc>
Ref decompose_in_constraint(FormulaArena<Alloc>& arena, Ref f) {
  if(impl::is_app_n(arena, f, IN, 2) && arena.is_set(arena.child(f, 1))) {
    Ref t = arena.child(f, 0);
    Ref set = arena.child(f, 1);
    size_t k = arena.arity(set);
    if(k == 1) {
      return impl::itv_to_formula(arena, t, arena.child(set, 0), arena.child(set, 1));
    }
    battery::vector<Ref, Alloc> disjunction(arena.get_allocator());
    disjunction.reserve(k);
    for(size_t i = 0; i < k; ++i) {
      disjunction.push_back(impl::itv_to_formula(arena, t, arena.child(set, 2*i), arena.child(set, 2*i + 1)));
    }
    return arena.make(OR, battery::span<const Ref>(disjunction.data(), disjunction.size()));
  }
  return f;
}

/** `t != u` as `t < u \/ t > u` (see `decompose_arith_neq_constraint` on `TFormula`). */
template <class Alloc>
Ref decompose_arith_neq_constraint(FormulaArena<Alloc>& arena, Ref f) {
  if(arena.is_app(f) && is_builtin(arena.op(f)) && arena.arity(f) == 2) {
    Sig sig = sig_of(arena.op(f));
    if(sig == ZNEQ || sig == RNEQ || sig == NEQ) {
      Sig lt = sig == ZNEQ ? ZLT : (sig == RNEQ ? RLT : LT);
      Sig gt = sig == ZNEQ ? ZGT : (sig == RNEQ ? RGT : GT);
      Ref a = arena.child(f, 0);
      Ref b = arena.child(f, 1);
      Ref l = arena.make(lt, {a, b});
      Ref g = arena.make(gt, {a, b});
      return arena.make(OR, {l, g});
    }
  }
  return f;
}


/* --- Building a formula of the same representation as another one (for the migration from `TFormula`) ---
 * A `Term` is read-only: the new formula is built in a `scratch` arena owned by the caller. */

template <class A, class E>
TFormula<A, E> make_binary_like(const TFormula<A, E>& lhs, Sig sig, const TFormula<A, E>& rhs, FormulaArena<A>&) {
  return TFormula<A, E>::make_binary(lhs, sig, rhs);
}

template <class A>
Term<A> make_binary_like(const Term<A>& lhs, Sig sig, const Term<A>& rhs, FormulaArena<A>& scratch) {
  Ref l = copy_into(lhs, scratch);
  Ref r = copy_into(rhs, scratch);
  return Term<A>(scratch, scratch.make(sig, {l, r}));
}

template <class A, class E>
std::optional<TFormula<A, E>> negate_like(const TFormula<A, E>& f, FormulaArena<A>&) {
  return negate(f);
}

template <class A>
std::optional<Term<A>> negate_like(const Term<A>& f, FormulaArena<A>& scratch) {
  Ref r = copy_into(f, scratch);
  auto n = negate(scratch, r);
  if(!n.has_value()) {
    return {};
  }
  return Term<A>(scratch, *n);
}


/* --- Queries on the formula held by an arena (the conjunction of its roots) --- */

template <class Alloc>
size_t num_quantified_vars(const FormulaArena<Alloc>& arena) {
  size_t n = 0;
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    n += num_quantified_vars(Term<Alloc>(arena, arena.roots()[i]));
  }
  return n;
}

template <class Alloc>
size_t num_constraints(const FormulaArena<Alloc>& arena) {
  size_t n = 0;
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    n += num_constraints(Term<Alloc>(arena, arena.roots()[i]));
  }
  return n;
}

template <class Alloc>
std::optional<SymID> find_maximize_var(const FormulaArena<Alloc>& arena) {
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    auto x = find_maximize_var(Term<Alloc>(arena, arena.roots()[i]));
    if(x.has_value()) {
      return x;
    }
  }
  return std::nullopt;
}

template <class Alloc>
std::optional<typename Term<Alloc>::Existential> find_existential_of(const FormulaArena<Alloc>& arena, const SymID& var) {
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    auto e = find_existential_of(Term<Alloc>(arena, arena.roots()[i]), var);
    if(e.has_value()) {
      return e;
    }
  }
  return std::nullopt;
}

template <class Alloc>
FormulaStatistics analyze_formula(const FormulaArena<Alloc>& arena) {
  FormulaStatistics stats;
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    stats.num_var_occurrences += analyze_formula(Term<Alloc>(arena, arena.roots()[i]), stats, false);
  }
  for(const auto& [var, occ] : stats.vars_occurrences) {
    stats.histogram_vars_degree[occ] += 1;
  }
  return stats;
}

}

#endif
