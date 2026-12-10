function [logp, grad] = logistic_logpost(b, X, y, tau)
% Log posterior (up to a constant) and gradient for Bayesian logistic
% regression with independent Cauchy(0, tau_j) priors on the coefficients
% (Gelman, Jakulin, Pittau & Su, 2008):
%
%   P(y_i = 1 | b) = sigma(X_i b),     b_j ~ Cauchy(0, tau_j).

    eta  = X * b;
    % log-likelihood: sum y*eta - log(1 + e^eta), computed stably
    loglik = sum(y .* eta - (max(eta, 0) + log1p(exp(-abs(eta)))));
    logp = loglik - sum(log1p((b ./ tau).^2));
    p    = 1 ./ (1 + exp(-eta));
    grad = X' * (y - p) - 2 * b ./ (tau.^2 + b.^2);
end
