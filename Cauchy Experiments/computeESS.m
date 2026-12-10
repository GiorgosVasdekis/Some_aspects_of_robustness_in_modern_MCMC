function [ess, acf] = computeESS(x, max_lag)
% Effective sample size of a scalar series via the initial positive
% sequence estimator (Geyer, 1992), plus the empirical ACF up to max_lag.
% Only meaningful for functionals with finite variance (e.g. bounded ones).
    if nargin < 2, max_lag = 50; end
    x = x(:) - mean(x);
    n = numel(x);
    L = min(n - 1, max(max_lag, 1000));
    c0 = sum(x.^2);
    rho = zeros(L + 1, 1);
    for k = 0:L
        rho(k + 1) = sum(x(1:n-k) .* x(1+k:n)) / c0;
    end
    % Geyer: sum pairs Gamma_m = rho(2m) + rho(2m+1) while positive
    tau = -1;
    for m = 0:floor((L - 1) / 2)
        G = rho(2*m + 1) + rho(2*m + 2);
        if G <= 0, break; end
        tau = tau + 2 * G;
    end
    ess = n / max(tau, 1e-12);
    acf = rho(1:max_lag + 1);
end
