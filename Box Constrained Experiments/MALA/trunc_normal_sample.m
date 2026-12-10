function X = trunc_normal_sample(d, R)
% d x R matrix of independent samples from N(0,1) restricted to [-1,1],
% by rejection (acceptance probability 0.68).
    X = randn(d, R);
    bad = abs(X) > 1;
    while any(bad(:))
        X(bad) = randn(nnz(bad), 1);
        bad = abs(X) > 1;
    end
end
