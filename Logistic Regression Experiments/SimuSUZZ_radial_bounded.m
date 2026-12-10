function [Y, info] = SimuSUZZ_radial_bounded(budget, x0, theta0, gradU, Mbound, delta, eps)
% Time-changed Zig-Zag targeting pi ∝ exp(-U) with the radial speed
%
%       s(x) = sqrt(1 + |x|^2),
%
% simulated with EXACT Poisson thinning, using an analytic bound on the
% switching rates that follows from a bound on the Hessian of U.
%
% Inputs
%   budget   number of gradient evaluations to spend (stopping rule)
%   x0       initial position (d x 1);  theta0 initial velocity in {-1,+1}^d
%   gradU    handle: gradU(x) = gradient of U at x (d x 1)
%   Mbound   d x d matrix with |d^2 U / dx_j dx_k| <= Mbound(j,k) everywhere
%   delta    time spacing of the returned skeleton
%   eps      window size: within a window every coordinate moves exactly eps
%
% Outputs
%   Y        skeleton positions at times delta, 2*delta, ...   (M x d)
%   info     struct: n_grad, n_flips, n_bound_violations, process_time
%
% Rates:  lambda_j = ( theta_j ( s dU/dx_j - x_j/s ) )^+.
% Bound on a window [0,T] in which every coordinate moves at most eps:
%   theta_j dU/dx_j(x(t)) <= theta_j dU/dx_j(x0) + eps * sum_k Mbound(j,k),
%   s(x(t)) <= max(s(x0), s(x(T)))  (s^2 = d(u^2+alpha) with u monotone),
%   |x_j|/s <= 1,
% so  sum_j lambda_j <= sum_j s_max (theta_j g_j + eps m_j)^+ + d.
% This bound is valid by construction; info.n_bound_violations should be 0.

    x = x0(:);  theta = theta0(:);  d = numel(x);
    m = sum(Mbound, 2);
    info = struct('n_grad', 0, 'n_flips', 0, 'n_bound_violations', 0, 'process_time', 0);

    cap = 1e6;                                   % preallocate event storage
    S = zeros(1, cap);  XE = zeros(d, cap);  TH = zeros(d, cap);
    S(1) = 0;  XE(:,1) = x;  TH(:,1) = theta;  ne = 1;  t = 0;

    while info.n_grad < budget
        % --- window: integrated speed eps (closed form) ---
        [T, xT] = window_end(x, theta, eps);
        smax = max(sqrt(1 + x'*x), sqrt(1 + xT'*xT));
        g = gradU(x);  info.n_grad = info.n_grad + 1;
        a = sum(smax * max(theta .* g + eps * m, 0)) + d + 1e-12;

        % --- thinning on [0, T] ---
        s = 0;  event = false;
        while true
            s = s - log(rand) / a;
            if s >= T, break; end
            xs = flow(x, theta, s);
            lv = rates(xs, theta, gradU);  info.n_grad = info.n_grad + 1;
            L = sum(lv);
            if L > a * (1 + 1e-9), info.n_bound_violations = info.n_bound_violations + 1; end
            if rand * a <= L, event = true; break; end
        end

        if ~event
            x = xT;  t = t + T;  continue;
        end
        x = xs;  t = t + s;
        i = find(rand * L <= cumsum(lv), 1, 'first');
        if isempty(i), i = d; end
        theta(i) = -theta(i);

        ne = ne + 1;
        if ne > cap
            S(end+cap) = 0;  XE(:, end+cap) = 0;  TH(:, end+cap) = 0;  cap = 2*cap;
        end
        S(ne) = t;  XE(:, ne) = x;  TH(:, ne) = theta;
    end
    info.n_flips = ne - 1;  info.process_time = t;

    % --- skeleton up to the last flip ---
    Mk = floor(S(ne) / delta);
    Y = zeros(Mk, d);  k = 1;
    for j = 1:Mk
        tm = j * delta;
        while S(k+1) < tm, k = k + 1; end
        Y(j, :) = flow(XE(:, k), TH(:, k), tm - S(k))';
    end
end

% -------------------------------------------------------------------------
function lv = rates(x, theta, gradU)
    s  = sqrt(1 + x'*x);
    lv = max(theta .* (s * gradU(x) - x / s), 0);
end

% -------------------------------------------------------------------------
function [u0, alpha, c, y, d] = invariants(x, theta)
% For dx/dt = theta*sqrt(1+|x|^2): y_i = x_i - theta_i theta_1 x_1 are constant,
% and u = x_1 + c/d solves du/dt = theta_1 sqrt(d) sqrt(u^2 + alpha).
    d = numel(x);
    y = x - theta(1) * theta * x(1);
    c = theta(1) * (y' * theta);
    alpha = (1 + y'*y) / d - c^2 / d^2;
    u0 = x(1) + c / d;
end

function xt = flow(x, theta, t)
% Exact solution of dx/dt = theta * sqrt(1 + |x|^2).
    [u0, alpha, c, y, d] = invariants(x, theta);
    u  = sqrt(alpha) * sinh(asinh(u0 / sqrt(alpha)) + theta(1) * sqrt(d) * t);
    x1 = u - c / d;
    xt = y + theta * theta(1) * x1;  xt(1) = x1;
end

function [T, xT] = window_end(x, theta, eps)
% Time T at which every coordinate has moved exactly eps, i.e. x_1 has moved
% by theta_1*eps, so u has moved by theta_1*eps.
    [u0, alpha, ~, ~, d] = invariants(x, theta);
    uT = u0 + theta(1) * eps;
    T  = theta(1) * (asinh(uT / sqrt(alpha)) - asinh(u0 / sqrt(alpha))) / sqrt(d);
    xT = x + theta * eps;
end
