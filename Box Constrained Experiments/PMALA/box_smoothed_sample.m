function X = box_smoothed_sample(d, R, lam)
% d x R matrix of exact samples from the one-dimensional marginal of the
% smoothed target, density propto exp(-x^2/2 - (|x|-1)_+^2 / (2 lam)),
% by rejection from N(0,1): accept x with probability exp(-(|x|-1)_+^2/(2 lam)).
    X = randn(d, R);
    bad = rand(d, R) > exp(-max(abs(X) - 1, 0).^2 / (2*lam));
    while any(bad(:))
        k = nnz(bad);  Z = randn(k, 1);
        X(bad) = Z;
        still = rand(k, 1) > exp(-max(abs(Z) - 1, 0).^2 / (2*lam));
        idx = find(bad);  bad(:) = false;  bad(idx(still)) = true;
    end
end
