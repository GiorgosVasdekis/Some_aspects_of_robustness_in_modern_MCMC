%% Time-transformed Zig-Zag on the 1-D Cauchy target, speed s(x) = sqrt(1+x^2).
%% Produces the four panels of the time-transformed Zig-Zag Cauchy figure.
%
% Budget: each run is stopped after exactly B gradient evaluations, the same
% as the number of iterations (= gradient evaluations) of the MALA runs in
% Run_Cauchy_1d_MALA.m, so that the comparison is at equal cost.
% The switching rate is (theta*x/sqrt(1+x^2))^+ <= 1, so rate_bound = 1
% gives exact Poisson thinning; each proposed event time costs one gradient.
% The process is recorded at unit time spacing (delta = 1) ("skeleton points");
% traceplots and autocorrelations are in skeleton points, the tail-error
% plot is against gradient evaluations.
clear; close all; clc;
if exist('cauchy_1d_zz_output.txt', 'file'), delete('cauchy_1d_zz_output.txt'); end
diary('cauchy_1d_zz_output.txt');           % everything printed below is also saved to this file

gU     = {@(x) 2*x / (1 + x^2)};      % dU/dx for U = log(1+x^2)
x0     = 0;  theta0 = 1;
delta  = 1;
B      = 1e4;                         % gradient evaluations per run
R      = 100;                         % independent runs for the tail error
p_true = 0.5 - atan(5)/pi;            % P(X >= 5) = 0.0628
max_lag = 50;

%% ---- single run: traceplots and ACF of arctan(X) ----
rng(2026);
[~, S, Y, ~, ~, info] = SimuSUZZ_d_exact([], x0, theta0, gU, delta, 1, [], B);
Y = Y(:);  M = numel(Y);
fprintf('Single run: %d gradient evaluations, %d flips, process time %.0f, %d skeleton points\n', ...
        info.n_grad, info.n_flips, S(end), M);
[ess_atan, acf] = computeESS(atan(Y), max_lag);
fprintf('ESS of arctan(X): %.0f   ESS of 1{X>=5}: %.0f   (from %d skeleton points, %d gradient evaluations)\n', ...
        ess_atan, computeESS(double(Y >= 5), max_lag), M, info.n_grad);

figure; plot(1:100, Y(1:100), 'b');  xlabel('Skeleton point'); ylabel('X');
saveas(gcf, 'Time_transformed_ZigZag_Traceplot_CauchyN104_First_100_iterations.jpg');
figure; plot(Y, 'b');                xlabel('Skeleton point'); ylabel('X');
saveas(gcf, 'Time_transformed_ZigZag_Traceplot_Cauchy_N104.jpg');
figure; plot(0:max_lag, acf, '-o');  xlabel('Lag'); ylabel('Autocorrelation of arctan(X)');
ylim([min(0, min(acf)) 1]);
saveas(gcf, 'Time_transformed_ZigZag_Autocorrelation_Cauchy_N104.jpg');

%% ---- R independent runs: squared relative error of P(X >= 5) ----
% For each g = 1..B, the estimate uses the skeleton points reached with at
% most g gradient evaluations (estimate 0, i.e. error 1, before the first).
sq = ones(B, R);  nskel = zeros(R, 1);
for r = 1:R
    rng(3026 + r);
    [~, ~, Yr, ~, ~, inf_r] = SimuSUZZ_d_exact([], x0, theta0, gU, delta, 1, [], B);
    Yr = Yr(:);  gs = inf_r.grad_at_skeleton(:);  nskel(r) = numel(Yr);
    hits = cumsum(Yr >= 5);
    cnt  = cumsum(accumarray(max(gs, 1), 1, [B 1]));    % skeleton points available after g evaluations
    ok   = cnt > 0;
    sq(ok, r) = ((hits(cnt(ok)) ./ cnt(ok) - p_true) / p_true).^2;
end
m  = mean(sq, 2);
se = std(sq, 0, 2) / sqrt(R);
g  = (1:B)';
figure; hold on;                                  % mean over the R runs, +-2 standard errors
fill([g; flipud(g)], [max(m - 2*se, 1e-4); flipud(m + 2*se)], [0.8 0.85 1], 'EdgeColor', 'none');
plot(g, m, 'b', 'LineWidth', 1.5);
set(gca, 'YScale', 'log');  ylim([1e-3 1e2]);   % common axes for the three methods
xlabel('Gradient evaluations'); ylabel('Mean squared relative error of P(X \geq 5)');
saveas(gcf, 'Time_transformed_ZigZag_estimation_squared_relative_error_CauchyN104.jpg');
q = [1000 5000 B];
fprintf('Skeleton points per run: mean %.0f\n', mean(nskel));
fprintf('Squared relative error at %d / %d / %d gradient evaluations: mean %.4f / %.4f / %.4f  (+- %.4f at %d)\n', ...
        q, m(q), 2*se(end), B);
save('results_cauchy_1d_zz.mat', 'm', 'se', 'B', 'R', 'delta', 'ess_atan', 'p_true');
diary off;
