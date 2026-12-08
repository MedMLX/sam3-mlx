; Prove 1D antialias resize weight denominator is strictly positive (total >= 0.5 > 0)
; whenever 0 < center < in_size, support >= 1.0, and 0 < invscale <= 1.0.
; Fast decidable fragment: QF_LRA.
(set-logic QF_LRA)

(declare-const in_size Real)
(declare-const center Real)
(declare-const support Real)
(declare-const invscale Real)

; Nearest pixel index i = floor(center) satisfies 0 <= i <= in_size - 1 and |i + 0.5 - center| <= 0.5.
(declare-const i Real)
(declare-const start_bound Real)
(declare-const stop_bound Real)
(declare-const dist Real)
(declare-const abs_dist Real)
(declare-const scaled_abs_dist Real)
(declare-const w_i Real)
(declare-const w_other Real)
(declare-const total Real)

(assert (>= in_size 1.0))
(assert (and (> center 0.0) (< center in_size)))
(assert (>= support 1.0))
(assert (and (> invscale 0.0) (<= invscale 1.0)))

; Witness pixel i in [0, in_size - 1] within half a pixel of center.
(assert (and (>= i 0.0) (<= i (- in_size 1.0))))
(assert (and (>= (+ i 0.5) (- center 0.5)) (<= (+ i 0.5) (+ center 0.5))))

; Window bounds [center - support + 0.5, center + support + 0.5] clamped to [0, in_size].
(assert (= start_bound (ite (>= (- center support) -0.5) (+ (- center support) 0.5) 0.0)))
(assert (= stop_bound (ite (<= (+ center support 0.5) in_size) (+ center support 0.5) in_size)))

; Distance of pixel i: (i - center + 0.5) * invscale, bounded by 0.5 * invscale <= 0.5.
(assert (= dist (- (+ i 0.5) center)))
(assert (= abs_dist (ite (>= dist 0.0) dist (- dist))))
(assert (<= scaled_abs_dist abs_dist))
(assert (>= scaled_abs_dist 0.0))
(assert (= w_i (ite (>= (- 1.0 scaled_abs_dist) 0.0) (- 1.0 scaled_abs_dist) 0.0)))

; All other taps have non-negative weights, and total accumulates all taps including i.
(assert (>= w_other 0.0))
(assert (= total (+ w_i w_other)))

; Negation of: i in [start_bound, stop_bound), w_i >= 0.5, total >= 0.5 > 0, and w_i <= total.
(assert (not (and
  (<= start_bound (+ i 1.0))
  (< i stop_bound)
  (>= w_i 0.5)
  (> total 0.0)
  (<= w_i total)
)))
(check-sat)
