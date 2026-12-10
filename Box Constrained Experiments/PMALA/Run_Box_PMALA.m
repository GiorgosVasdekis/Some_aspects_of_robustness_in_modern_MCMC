%% Proximal MALA on the 10^4-dimensional box-constrained Gaussian (Example
%% 3.4), for Section 3.2.3: MALA on the Moreau-Yosida-smoothed target
%%   pi^lam(x) propto exp(-||x||^2/2 - dist(x,B)^2/(2 lam)),  B = [-1,1]^d,
%% for two values of lam. Produces, for each lam, a traceplot and a histogram
%% of the first coordinate (PMALA_Traceplot_Truncated_Gauss_lam<k>.jpg,
%% PMALA_Histogram_Truncated_Gauss_lam<k>.jpg), and prints a summary table.
%
% For each lam:
%   1. exact properties of pi^lam by quadrature: mass outside the box and
%      second moment of a coordinate (the bias of the smoothing);
%   2. step-size tuned to 57% acceptance at stationarity (the smooth-target
%      rule now applies), by bisection on short chains started at exact
%      samples of pi^lam (box_smoothed_sample.m);
%   3. one run of N iterations from x0 = (0.5, ..., 0.5): traceplot and
%      histogram, with the densities of pi and pi^lam overlaid;
%   4. R runs of N_mse iterations from x0: acceptance, MSE of the estimated
%      mean (averaged over coordinates), empirical mass outside the box.
% Budget: MALA in Figure fig:MALA.Truncated.Gauss uses N = 1e6 iterations;
% the single runs here use the same N; the replicated runs use N_mse = 1e5
% (fewer, i.e. a conservative comparison) to keep the cost moderate.
clear; close all; clc; diary off;
cd(fileparts(mfilename('fullpath')));
if exist('box_pmala_output.txt', 'file'), delete('box_pmala_output.txt'); end
diary('box_pmala_output.txt');

d  = 1e4;
N  = 1e6;                             % iterations of the single runs (as for MALA)
N_mse = 1e5;  R = 10;                 % replicated runs
x0 = 0.5 * ones(d, 1);
lams = [0.01 0.001];
a_target = 0.57;                      % acceptance rate to tune to
Ztr = erf(1/sqrt(2));                 % P(|N(0,1)| <= 1): normalising constant of pi's marginal
fprintf('d = %d; single runs N = %d; replicated runs: %d x %d iterations\n', d, N, R, N_mse);

for k = 1:numel(lams)
    lam = lams(k);
    fprintf('\n===== lambda = %g =====\n', lam);

    %% 1. exact properties of the smoothed marginal (quadrature)
    f = @(x) exp(-x.^2/2 - max(abs(x) - 1, 0).^2 / (2*lam));
    Zl   = integral(f, -Inf, Inf);
    pout = 2 * integral(f, 1, Inf) / Zl;                       % mass outside the box
    m2   = integral(@(x) x.^2 .* f(x), -Inf, Inf) / Zl;        % E_{pi^lam}[x_i^2]
    m2_true = 1 - 2 * exp(-0.5) / sqrt(2*pi) / Ztr;            % E_pi[x_i^2] = 0.2911
    fprintf('exact: mass outside the box %.4f; E[x_i^2] = %.4f under pi^lam vs %.4f under pi\n', pout, m2, m2_true);

    %% 2. tune h to a_target acceptance at stationarity
    rng(500 + k);
    lo = log(1e-7);  hi = log(1);
    for it = 1:16
        mid = (lo + hi) / 2;
        Xs = box_smoothed_sample(d, 4, lam);
        a = mean(pmala_box_chains(exp(mid), lam, 400, Xs, 4, d));
        if a > a_target, lo = mid; else, hi = mid; end
    end
    h = exp((lo + hi) / 2);
    fprintf('tuned step-size h = %.3e (acceptance %.2f at stationarity); per-coordinate move sqrt(2h) = %.3f\n', h, a_target, sqrt(2*h));

    %% 3. single run: traceplot and histogram
    rng(2026);
    tic;
    [acc1, mse1, x1, pout1] = pmala_box_chains(h, lam, N, x0, 1, d);
    x1_runs(:, k) = x1;                %#ok<SAGROW>  traces kept for re-plotting
    fprintf('single run: acceptance %.3f, MSE of the mean %.2e, fraction outside the box %.4f  [%.0f s]\n', acc1, mse1, pout1, toc);
    figure; plot(x1, 'b'); xlabel('Iteration'); ylabel('x_1'); ylim([-1.3 1.3]);
    saveas(gcf, sprintf('PMALA_Traceplot_Truncated_Gauss_lam%d.jpg', k));
    figure; histogram(x1, 60, 'Normalization', 'pdf', 'EdgeColor', 'none'); hold on;
    xx = linspace(-1.3, 1.3, 600);
    plot(xx, exp(-xx.^2/2) / sqrt(2*pi) / Ztr .* (abs(xx) <= 1), 'r', 'LineWidth', 2);
    plot(xx, f(xx) / Zl, 'k--', 'LineWidth', 1.5);
    xlabel('x_1'); ylabel('Density'); xlim([-1.3 1.3]); ylim([0 1.1]);   % room for the legend above the densities
    legend('Samples', 'Target \pi', sprintf('Smoothed target \\pi^\\lambda, \\lambda = %g', lam), 'Location', 'north');
    saveas(gcf, sprintf('PMALA_Histogram_Truncated_Gauss_lam%d.jpg', k));

    %% 4. replicated runs
    rng(3000 + k);
    tic;
    [acc, mse, ~, poutR] = pmala_box_chains(h, lam, N_mse, x0, R, d);
    fprintf('%d runs of %d iterations: acceptance %.3f (+- %.3f), MSE of the mean %.2e (+- %.1e), fraction outside %.4f  [%.0f s]\n', ...
            R, N_mse, mean(acc), 2*std(acc)/sqrt(R), mean(mse), 2*std(mse)/sqrt(R), poutR, toc);
    res(k) = struct('lam', lam, 'h', h, 'pout_exact', pout, 'm2', m2, 'acc1', acc1, 'mse1', mse1, ...
                    'pout1', pout1, 'acc', acc, 'mse', mse, 'poutR', poutR);                %#ok<SAGROW>
end

fprintf('\n%-8s %-10s %-10s %-12s %-14s %-12s\n', 'lambda', 'h', 'accept.', 'MSE (mean)', 'outside (exact)', 'outside (emp.)');
for k = 1:numel(lams)
    fprintf('%-8g %-10.2e %-10.3f %-12.2e %-14.4f %-12.4f\n', res(k).lam, res(k).h, mean(res(k).acc), mean(res(k).mse), res(k).pout_exact, res(k).poutR);
end
fprintf('(MALA with the hard constraint, N = 1e6, h = 5e-7: MSE of the mean of x_1 about 0.25, see Figure fig:MALA.Truncated.Gauss)\n');
save('results_box_pmala.mat', 'res', 'd', 'N', 'N_mse', 'R', 'lams', 'm2_true', 'x1_runs');
diary off;
