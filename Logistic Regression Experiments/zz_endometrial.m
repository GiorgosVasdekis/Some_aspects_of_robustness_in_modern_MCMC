function [Z, acc, n_grad, n_viol, n_flips] = zz_endometrial(budget, x0, gradU, Mbound, delta, eps)
% Time-changed Zig-Zag (radial speed) with a gradient budget; initial
% velocity drawn uniformly from {-1,+1}^d. Returns the skeleton (M x d).
    theta0 = 2 * (rand(numel(x0), 1) < 0.5) - 1;
    [Z, info] = SimuSUZZ_radial_bounded(budget, x0, theta0, gradU, Mbound, delta, eps);
    acc = NaN;  n_grad = info.n_grad;  n_viol = info.n_bound_violations;  n_flips = info.n_flips;
end
