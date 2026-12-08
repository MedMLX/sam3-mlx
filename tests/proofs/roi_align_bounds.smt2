; Prove ROI Align clamping bounds, inverted-box positivity, and factored stride safety.
; Fast decidable fragment: QF_LIA.
(set-logic QF_LIA)

; 1. Arbitrary positive spatial dimensions H >= 1, W >= 1 and raw non-negative floor indices.
(declare-const H Int)
(declare-const W Int)
(declare-const y_low_raw Int)
(declare-const x_low_raw Int)
(assert (>= H 1))
(assert (>= W 1))
(assert (>= y_low_raw 0))
(assert (>= x_low_raw 0))

(declare-const y_low Int)
(declare-const y_high Int)
(declare-const x_low Int)
(declare-const x_high Int)
(assert (= y_low (ite (>= y_low_raw (- H 1)) (- H 1) y_low_raw)))
(assert (= y_high (ite (>= y_low_raw (- H 1)) (- H 1) (+ y_low_raw 1))))
(assert (= x_low (ite (>= x_low_raw (- W 1)) (- W 1) x_low_raw)))
(assert (= x_high (ite (>= x_low_raw (- W 1)) (- W 1) (+ x_low_raw 1))))

; 2. Inverted or degenerate box coordinates (integer bounds x2 < x1 or y2 < y1).
(declare-const x1 Int)
(declare-const x2 Int)
(declare-const y1 Int)
(declare-const y2 Int)
(declare-const roi_w Int)
(declare-const roi_h Int)
(assert (= roi_w (ite (>= (- x2 x1) 1) (- x2 x1) 1)))
(assert (= roi_h (ite (>= (- y2 y1) 1) (- y2 y1) 1)))

; 3. Factored 2-variable stride bounds for SAM 3 feature maps (N=2, C=256, H=72, W=72, PH=7, PW=7, K=8).
(declare-const b Int)
(declare-const c Int)
(declare-const k Int)
(declare-const ph Int)
(declare-const pw Int)
(declare-const fy Int)
(declare-const fx Int)
(assert (and (>= b 0) (< b 2)))
(assert (and (>= c 0) (< c 256)))
(assert (and (>= k 0) (< k 8)))
(assert (and (>= ph 0) (< ph 7)))
(assert (and (>= pw 0) (< pw 7)))
(assert (and (>= fy 0) (< fy 72)))
(assert (and (>= fx 0) (< fx 72)))

(declare-const in_offset Int)
(declare-const out_offset Int)
(assert (= in_offset (+ (* (+ (* (+ (* b 256) c) 72) fy) 72) fx)))
(assert (= out_offset (+ (* (+ (* (+ (* k 256) c) 7) ph) 7) pw)))

; Negation of all safety invariants: must be UNSAT.
(assert (not (and
  (>= y_low 0) (<= y_low (- H 1))
  (>= y_high 0) (<= y_high (- H 1))
  (<= y_low y_high) (<= y_high (+ y_low 1))
  (>= x_low 0) (<= x_low (- W 1))
  (>= x_high 0) (<= x_high (- W 1))
  (<= x_low x_high) (<= x_high (+ x_low 1))
  (>= roi_w 1) (>= roi_h 1)
  (>= in_offset 0) (< in_offset (* 2 256 72 72))
  (>= out_offset 0) (< out_offset (* 8 256 7 7))
)))
(check-sat)
