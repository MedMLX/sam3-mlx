; One step of the Metal forest join. A zero link means root. Otherwise the
; link holds the bitwise complement of a strictly smaller tile index.
(set-logic QF_BV)
(define-sort U () (_ BitVec 32))
(declare-const hi U)
(declare-const lo U)
(declare-const prior U)
(define-fun root () Bool (= prior #x00000000))
(define-fun old () U (bvnot prior))
(assert (bvult lo hi))
(assert (or root (bvult old hi)))

; The atomic maximum installs the smaller parent. A previous parent creates
; a pending join of old and lo, both strictly below the original hi.
(define-fun use-lo () Bool (bvuge (bvnot lo) prior))
(define-fun stored () U (ite use-lo (bvnot lo) prior))
(define-fun invariant () Bool
  (and (distinct stored #x00000000) (bvult (bvnot stored) hi)
       (= (bvnot stored) (ite (bvule lo old) lo old))
       (or root (bvult (ite (bvugt old lo) old lo) hi))))

; Arbitrary component colors must satisfy exactly the same equalities
; before the update and after the update plus the pending join.
(declare-const a U)
(declare-const b U)
(declare-const c U)
(define-fun before () Bool (and (= a b) (or root (= a c))))
(define-fun after () Bool (and (= a (ite use-lo b c)) (or root (= b c))))
; Are any dependencies lost when an earlier tile already joins a pair?
; Each letter pair denotes one active pixel. The three contacts being
; pruned are the tiles on the upper left, upper right and left.
(declare-const tl Bool)
(declare-const tr Bool)
(declare-const bl Bool)
(declare-const u0 Bool)
(declare-const u1 Bool)
(declare-const l0 Bool)
(declare-const l1 Bool)
(declare-const ul Bool)
(declare-const ur Bool)
(declare-const id U)
(declare-const upper U)
(declare-const left U)
(declare-const nw U)
(declare-const ne U)
(assert (=> (and ul u0) (= nw upper)))
(assert (=> (and ur u1) (= ne upper)))
(assert (=> (and l0 u0) (= left upper)))
(define-fun top-edge () Bool (and (or tl tr) (or u0 u1)))
(define-fun left-edge () Bool (and (or tl bl) (or l0 l1)))
(define-fun all-edges () Bool
  (and (=> top-edge (= id upper))
       (=> (and ul tl) (= id nw))
       (=> (and ur tr) (= id ne))
       (=> left-edge (= id left))))
(define-fun kept-edges () Bool
  (and (=> top-edge (= id upper))
       (=> (and ul tl (not u0)) (= id nw))
       (=> (and ur tr (not u1)) (= id ne))
       (=> (and left-edge (not (and l0 u0 (or tl tr)))) (= id left))))
(assert (not (and invariant (= before after) (= all-edges kept-edges))))
(check-sat)
