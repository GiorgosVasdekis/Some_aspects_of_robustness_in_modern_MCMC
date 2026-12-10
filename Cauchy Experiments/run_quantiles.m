function [med, lo, hi] = run_quantiles(A, plo, phi)
% Row-wise median and empirical quantiles of A (one column per run),
% without the Statistics Toolbox.
    R = size(A, 2);
    As = sort(A, 2);
    med = median(A, 2);
    lo  = As(:, max(1, ceil(plo * R)));
    hi  = As(:, min(R, ceil(phi * R)));
end
