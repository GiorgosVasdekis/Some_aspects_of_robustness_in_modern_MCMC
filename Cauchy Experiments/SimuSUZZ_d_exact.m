function [X, S, Y, Steps, Theta, info] = SimuSUZZ_d_exact(N, x0, theta0, gU, delta, rate_bound, max_window, max_grad)
% Time-transformed ("Speed-Up") Zig-Zag process with speed s(x) = sqrt(1 + |x|^2),
% targeting pi ∝ exp(-U).
%
% Inputs
%   N          number of velocity flips (ignored if max_grad is given)
%   x0, theta0 initial position and velocity (theta0 in {-1,+1}^d)
%   gU         cell array, gU{i}(x) = d/dx_i U(x)
%   delta      time spacing of the returned skeleton
%   rate_bound (optional) a constant upper bound on the total switching
%              rate. If given, it is used for exact Poisson thinning.
%              For the 1-D Cauchy target the rate is (theta*x/sqrt(1+x^2))^+ <= 1,
%              so rate_bound = 1 is exact.
%              If omitted, a local bound is found numerically (fminbnd) on
%              windows of length <= 1; this is not guaranteed to be an upper
%              bound, so violations are counted in info.n_bound_violations.
%   max_window (optional, default 1) maximal length of the thinning windows
%              when rate_bound is not given. Because the speed grows with |x|,
%              a long window can carry the state far out, where the rate (and
%              hence the numerical bound) is huge and thinning stalls. Use a
%              short window (e.g. 0.05) for the Cauchy regression.
%   max_grad   (optional) budget of gradient evaluations. If given, the
%              process is run until exactly max_grad gradient evaluations
%              have been made, whatever the number of flips; the path ends
%              at the time of the last evaluation.
%
% Cost: one gradient evaluation per proposed event time (the gradient at
% an accepted event time is reused to choose the flipping coordinate).
% With the numerical bound, the evaluations made by fminbnd are counted too.
%
% Outputs
%   X, S, Theta  positions, times and velocities at flip times
%   Y, Steps     skeleton: positions at times delta, 2*delta, ...
%   info         struct with fields n_flips, n_rate_evals, n_bound_violations,
%                n_grad (gradient evaluations), grad_times (process time of
%                each gradient evaluation), grad_at_skeleton (number of
%                gradient evaluations made before each skeleton time)
%
% FIX (Oct 2026): exactFlow_d used y = x - theta(1)*theta instead of
% y = x - theta(1)*theta*x(1), so the simulated path did not solve
% dx/dt = theta * s(x). The flow is now written in a numerically stable
% asinh/sinh form and checked against an ODE solver. The +-1e6 clamp on
% positions has been removed (it altered the dynamics).

    if nargin < 6, rate_bound = []; end
    if nargin < 7 || isempty(max_window), max_window = 1; end
    if nargin < 8 || isempty(max_grad), max_grad = Inf; end
    if isfinite(max_grad), N = max_grad; end        % at most one flip per evaluation

    x0 = x0(:);  theta0 = theta0(:);
    d  = length(x0);

    X = zeros(d, N+1);      X(:,1) = x0;
    Theta = zeros(d, N+1);  Theta(:,1) = theta0;
    S = zeros(1, N+1);
    gtimes = zeros(1, min(N, 1e7));  ng = 0;        % times of gradient evaluations

    x = x0;  theta = theta0;  t = 0;
    info = struct('n_flips', 0, 'n_rate_evals', 0, 'n_bound_violations', 0, 'n_grad', 0);

    rates = @(xx, th) switching_rates(xx, th, gU);
    n = 1;  stop = false;
    while n <= N && ~stop
        mu = @(tt) sum(rates(exactFlow_d(x, theta, tt), theta));

        % ---- dominating constant on the window [0, t_run] ----
        if ~isempty(rate_bound)
            t_run = 1;  a = rate_bound;
        else
            mu0   = mu(0);
            t_run = min(max_window, 1 / max(mu0, eps));
            [t_max, ~, ~, out] = fminbnd(@(tt) -mu(tt), 0, t_run);
            a     = 2 * max(mu0, mu(t_max)) + 1e-12;    % safety margin 2 (was 1.05)
            k = out.funcCount + 2;                      % mu0, fminbnd, mu(t_max)
            gtimes(ng+1:ng+k) = t;  ng = ng + k;
        end

        % ---- Poisson thinning on [0, t_run] ----
        s = 0;  event = false;
        while true
            s = s - log(rand) / a;
            if s >= t_run, break; end
            xs = exactFlow_d(x, theta, s);
            lv = rates(xs, theta);  m = sum(lv);
            info.n_rate_evals = info.n_rate_evals + 1;
            ng = ng + 1;  gtimes(ng) = t + s;
            if m > a, info.n_bound_violations = info.n_bound_violations + 1; end
            if rand * a <= m, event = true; break; end
            if ng >= max_grad, stop = true; break; end
        end

        if stop                        % budget used up: end the path at t + s
            x = xs;  t = t + s;
            n = n + 1;  X(:, n) = x;  Theta(:, n) = theta;  S(n) = t;
            break;
        end
        if ~event                      % no event in window: move to its end
            x = exactFlow_d(x, theta, t_run);
            t = t + t_run;
            continue;
        end

        % ---- event at time s: move, choose coordinate, flip ----
        x = xs;
        t = t + s;
        i  = find(rand * sum(lv) <= cumsum(lv), 1, 'first');
        if isempty(i), i = d; end
        theta(i) = -theta(i);

        n = n + 1;
        X(:, n) = x;  Theta(:, n) = theta;  S(n) = t;
        info.n_flips = info.n_flips + 1;
        if isfinite(max_grad)
            stop = ng >= max_grad;
        elseif mod(n-1, max(1, round(N/10))) == 0
            fprintf('SUZZ: %d / %d flips\n', n-1, N);
        end
    end
    X = X(:, 1:n);  Theta = Theta(:, 1:n);  S = S(1:n);
    info.n_grad = ng;  info.grad_times = gtimes(1:ng);

    [Y, Steps] = skeleton(delta, S, X, Theta);
    % number of gradient evaluations made up to each skeleton time
    info.grad_at_skeleton = zeros(1, numel(Steps));
    j = 0;
    for m = 1:numel(Steps)
        while j < ng && gtimes(j+1) <= Steps(m), j = j + 1; end
        info.grad_at_skeleton(m) = j;
    end
end

% -------------------------------------------------------------------------
function lv = switching_rates(x, theta, gU)
% lambda_i = ( theta_i * ( s(x) dU/dx_i - ds/dx_i ) )^+
    s  = sqrt(1 + sum(x.^2));
    gv = zeros(length(gU), 1);
    for i = 1:length(gU)
        v = gU{i}(x);  gv(i) = v(1);
    end
    lv = max(theta .* (s * gv - x / s), 0);
end

% -------------------------------------------------------------------------
function xt = exactFlow_d(x, theta, t)
% Solves dx/dt = theta * sqrt(1 + |x|^2) exactly.
% Invariants: y_i = x_i - theta_i*theta_1*x_1 (y_1 = 0). With
% c = theta_1 * sum_i y_i theta_i, u = x_1 + c/d satisfies
% du/dt = theta_1 sqrt(d) sqrt(u^2 + alpha), alpha = (1+|y|^2)/d - c^2/d^2 > 0,
% so u(t) = sqrt(alpha) sinh( asinh(u0/sqrt(alpha)) + theta_1 sqrt(d) t ).
    d = length(x);
    y = x - theta(1) * theta * x(1);                    % <-- was theta(1)*theta
    c = theta(1) * (y' * theta);
    alpha = (1 + sum(y.^2)) / d - c^2 / d^2;
    u0 = x(1) + c / d;
    u  = sqrt(alpha) * sinh(asinh(u0 / sqrt(alpha)) + theta(1) * sqrt(d) * t);
    x1 = u - c / d;
    xt = y + theta * theta(1) * x1;
    xt(1) = x1;
end

% -------------------------------------------------------------------------
function [Y, Steps] = skeleton(delta, S, X, Theta)
% Positions at times delta, 2*delta, ..., up to the last flip time.
    M = floor(S(end) / delta);
    d = size(X, 1);
    Y = zeros(d, M);  Steps = (1:M) * delta;
    k = 1;
    for m = 1:M
        tm = Steps(m);
        while S(k+1) < tm, k = k + 1; end
        Y(:, m) = exactFlow_d(X(:, k), Theta(:, k), tm - S(k));
    end
end
