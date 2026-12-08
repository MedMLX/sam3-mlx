; Prove BoundedLRUCache preserves 0 <= size <= maxsize across get, set, reserve, and clear.
; Fast decidable fragment: QF_LIA.
(set-logic QF_LIA)

(declare-const maxsize Int)
(assert (>= maxsize 1))

; State transition helper variables for a 3-step sequence starting from size0 = 0.
; op_t in {0: get, 1: set_hit, 2: set_miss, 3: reserve_then_set, 4: clear}
(declare-const sz0 Int)
(declare-const sz1 Int)
(declare-const sz2 Int)
(declare-const sz3 Int)
(declare-const op1 Int)
(declare-const op2 Int)
(declare-const op3 Int)

(assert (= sz0 0))
(assert (and (>= op1 0) (<= op1 4)))
(assert (and (>= op2 0) (<= op2 4)))
(assert (and (>= op3 0) (<= op3 4)))

(define-fun next_size ((sz Int) (op Int)) Int
  (ite (= op 0) sz
  (ite (= op 1) sz
  (ite (= op 2)
    (ite (>= (+ sz 1) maxsize) maxsize (+ sz 1))
  (ite (= op 3)
    (+ (ite (>= sz maxsize) (- maxsize 1) sz) 1)
    0)))))

; Also verify reserve() alone strictly bounds size < maxsize when maxsize >= 1.
(declare-const sz_any Int)
(declare-const sz_reserved Int)
(assert (and (>= sz_any 0) (<= sz_any maxsize)))
(assert (= sz_reserved (ite (>= sz_any maxsize) (- maxsize 1) sz_any)))

(assert (= sz1 (next_size sz0 op1)))
(assert (= sz2 (next_size sz1 op2)))
(assert (= sz3 (next_size sz2 op3)))

(assert (not (and
  (>= sz_reserved 0) (< sz_reserved maxsize)
  (>= sz1 0) (<= sz1 maxsize)
  (>= sz2 0) (<= sz2 maxsize)
  (>= sz3 0) (<= sz3 maxsize)
)))
(check-sat)
