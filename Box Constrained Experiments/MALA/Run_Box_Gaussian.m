%% MALA on the 10^4-dimensional box-constrained Gaussian: product of N(0,1)
%% restricted to [-1,1]^d. Produces the four panels of the figure
%% fig:MALA.Truncated.Gauss.
%
% Paper convention: x' = x + h * grad log pi(x) + sqrt(2h) * xi, with
% grad log pi(x) = -x inside the box; a proposal outside the box is rejected.
%
% First row: traceplot and histogram of the first coordinate of one run of
% N iterations from x0 = (0.5, ..., 0.5) at the step-size h1 whose
% acceptance rate at stationarity is closest to 50% (chosen by the script
% from the grid, from the stationarity runs below).
% Second row: average acceptance rate and mean squared error of the
% estimate of the target mean (zero), i.e. the average over coordinates of
% the squared sample mean after N iterations, over R independent runs from
% x0 on a logarithmic grid of step-sizes, with +-2 standard errors.
% The acceptance panel also shows the acceptance rate at stationarity,
% estimated from short runs initialised at an exact sample from the target
% (available here, since the target is a product of truncated normals).
% No burn-in is discarded.
%
% Cost: the sweep is R * N * numel(h_grid) iterations in dimension d;
% with R = 20, N = 1e5 and 9 step-sizes expect 1-2 hours (a projection is
% printed after the first step-size). For a quick check, set R = 5.
clear; close all; clc; diary off;
cd(fileparts(mfilename('fullpath')));   % work in the folder containing this script
if exist('box_gaussian_output.txt', 'file'), delete('box_gaussian_output.txt'); end
diary('box_gaussian_output.txt');

d  = 1e4;
N  = 1e5;                             % iterations per run
R  = 20;                              % independent runs per step-size
x0 = 0.5 * ones(d, 1);
h_grid = [1e-8 3e-8 1e-7 3e-7 1e-6 3e-6 1e-5 3e-5 1e-4];
N_stat = 1e4;  R_stat = 10;           % for the acceptance rate at stationarity

%% ---- single run: traceplot and histogram ----
%% ---- acceptance rate at stationarity ----
nh = numel(h_grid);
acc_stat = zeros(R_stat, nh);
for j = 1:nh
    rng(4000 + j);
    Xs = trunc_normal_sample(d, R_stat);               % exact samples from the target
    acc_stat(:, j) = box_chains(h_grid(j), N_stat, Xs, R_stat, d);
    fprintf('h = %.0e   acceptance at stationarity %.3f (+- %.3f)\n', h_grid(j), ...
            mean(acc_stat(:, j)), 2*std(acc_stat(:, j))/sqrt(R_stat));
end

% step-size for the first row: stationary acceptance closest to 50%
[~, j1] = min(abs(mean(acc_stat, 1) - 0.5));  h1 = h_grid(j1);
fprintf('first-row step-size: h1 = %.0e (acceptance at stationarity %.2f)\n', h1, mean(acc_stat(:, j1)));

%% ---- single run at h1: traceplot and histogram ----
fprintf('d = %d, N = %d iterations per run (budget N*d = %.1e coordinate-gradient evaluations)\n', d, N, N*d);
rng(2026);
tic;
[acc1, mse1, x1] = box_chains(h1, N, x0, 1, d);
fprintf('single run: h = %g, acceptance %.3f, MSE of the mean %.4f, x_1 range [%.2f, %.2f]  (%.0f s)\n', ...
        h1, acc1, mse1, min(x1), max(x1), toc);
figure; plot(x1, 'b'); xlabel('Iteration'); ylabel('x_1'); ylim([-1 1]);
saveas(gcf, 'MALA_Traceplot_Truncated_Gauss_many_d.jpg');
figure; histogram(x1, 50, 'Normalization', 'pdf', 'EdgeColor', 'none'); hold on;
xx = linspace(-1, 1, 400); Z = erf(1/sqrt(2));          % P(|N(0,1)| <= 1)
plot(xx, exp(-xx.^2/2) / sqrt(2*pi) / Z, 'r', 'LineWidth', 2);
xlabel('x_1'); ylabel('Density'); legend('Samples', 'Target density'); xlim([-1 1]);
saveas(gcf, 'MALA_Histogram_Truncated_Gauss_Many_d.jpg');

%% ---- sweep from x0: acceptance and MSE, R runs each ----
acc = zeros(R, nh);  mse = zeros(R, nh);
for j = 1:nh
    rng(3000 + j);
    tic;
    [acc(:, j), mse(:, j)] = box_chains(h_grid(j), N, x0, R, d);
    el = toc;
    fprintf('h = %.0e   acceptance from x0 %.3f (+- %.3f)   MSE %.4f (+- %.4f)   [%.0f s, %d of %d step-sizes done]\n', h_grid(j), ...
            mean(acc(:, j)), 2*std(acc(:, j))/sqrt(R), mean(mse(:, j)), 2*std(mse(:, j))/sqrt(R), el, j, nh);
    if j == 1, fprintf('   (projected time for this sweep: %.1f h)\n', el * nh / 3600); end
end

ma = mean(acc, 1);  sa = 2 * std(acc, 0, 1) / sqrt(R);
ms = mean(acc_stat, 1);  ss = 2 * std(acc_stat, 0, 1) / sqrt(R_stat);
mm = mean(mse, 1);  sm = 2 * std(mse, 0, 1) / sqrt(R);
figure; errorbar(h_grid, ma, sa, 'o-', 'LineWidth', 1.5); hold on;
errorbar(h_grid, ms, ss, 's--', 'LineWidth', 1.5);
plot(h1 * [1 1], [1e-4 1], 'k:');
set(gca, 'XScale', 'log', 'YScale', 'log'); xlim([h_grid(1)/2, h_grid(end)*2]); ylim([1e-3 1.2]);
xlabel('Step-size h'); ylabel('Average acceptance rate');
legend(sprintf('run of %d iterations from x_0', N), 'at stationarity', 'Location', 'southwest');
saveas(gcf, 'MALA_Truncated_Gauss_Accepance_rate_per_stepsize.jpg');
figure; errorbar(h_grid, mm, sm, 's-', 'LineWidth', 1.5); hold on;
plot(h1 * [1 1], [0 0.5], 'k:');
set(gca, 'XScale', 'log'); xlim([h_grid(1)/2, h_grid(end)*2]); ylim([0 0.4]);
plot([h_grid(1)/2, h_grid(end)*2], 0.25 * [1 1], 'r:');      % squared error of the initial point
xlabel('Step-size h'); ylabel('Mean squared error of the estimated mean');
legend(sprintf('%d runs of %d iterations from x_0', R, N), 'step-size of the first row (50% at stationarity)', 'estimate = x_0 (0.25)', 'Location', 'southeast');
saveas(gcf, 'MALA_Truncated_Gauss_MSE_per_stepsize.jpg');

save('results_box_gaussian.mat', 'd', 'N', 'R', 'h1', 'h_grid', 'acc1', 'mse1', 'acc', 'mse', 'acc_stat', 'N_stat', 'R_stat');
diary off;
