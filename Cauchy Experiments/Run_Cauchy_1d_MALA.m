%% MALA and transformed MALA on the one-dimensional Cauchy target
%% pi(x) propto 1/(1+x^2). Produces the four panels of the MALA Cauchy
%% figure and the four panels of the transformed-MALA Cauchy figure.
%
% Paper convention: x' = x + h * grad log pi(x) + sqrt(2h) * xi.
% Transformed MALA: MALA on the push-forward of pi under
%   f(x) = sign(x) log(1+|x|),  f^{-1}(y) = sign(y) (e^{|y|} - 1),
% with samples mapped back by f^{-1}.
%
% Step-sizes: for each method, chosen from a grid by maximising the ESS of
% the bounded functional arctan(X) over pilot runs (the raw coordinate has
% no finite variance, so its ESS is not well defined).
% Autocorrelations and ESS are reported for arctan(X).
% Tail-event error: P(X >= 5) = 1/2 - atan(5)/pi, 100 independent chains,
% mean squared relative error with +-2 standard-error band.
% All chains start at x = 0; no burn-in is discarded.
clear; close all; clc;
if exist('cauchy_1d_mala_output.txt', 'file'), delete('cauchy_1d_mala_output.txt'); end
diary('cauchy_1d_mala_output.txt');           % everything printed below is also saved to this file

N      = 1e4;                         % iterations per chain
R      = 100;                         % chains for the tail-error plot
R_pil  = 50;                          % chains per step-size in the pilot
x0     = 0;
p_true = 0.5 - atan(5)/pi;            % 0.0628
max_lag = 50;

% log-density and gradient, elementwise
lp_x = @(x) -log1p(x.^2);
gl_x = @(x) -2*x ./ (1 + x.^2);
% push-forward under f: y -> x = sign(y)(e^|y|-1), log-Jacobian |y|
finv = @(y) sign(y) .* expm1(abs(y));
lp_y = @(y) lp_x(finv(y)) + abs(y);
gl_y = @(y) gl_x(finv(y)) .* exp(abs(y)) + sign(y);

samplers = struct( ...
  'name',  {'MALA', 'Transformed MALA'}, ...
  'tag',   {'MALA', 'Transformed_MALA'}, ...
  'lp',    {lp_x, lp_y}, ...
  'gl',    {gl_x, gl_y}, ...
  'back',  {@(z) z, finv}, ...
  'grid',  {[0.1 0.5 1 2 3 5 7 10 15 20 50], [0.05 0.1 0.2 0.5 1 1.5 2 3]});
% figure file names used in the manuscript
fn.MALA.first = 'MALA_traceplot_Cauchy_N104_First_100_iterations.jpg';
fn.MALA.trace = 'MALA_traceplot_Cauchy_N104.jpg';
fn.MALA.acf   = 'MALA_autocorrelation_Cauchy_N104.jpg';
fn.MALA.err   = 'MALA_estimation_squared_relative_error_CauchyN104.jpg';
fn.Transformed_MALA.first = 'Transformed_MALA_traceplot_CauchyN104_First_100_iterations.jpg';
fn.Transformed_MALA.trace = 'Transformed_MALA_traceplot_CauchyN104.jpg';
fn.Transformed_MALA.acf   = 'Transformed_MALA_autocorrelation_Cauchy_N104.jpg';
fn.Transformed_MALA.err   = 'Transformed_MALA_estimation_squared_relative_error_CauchyN104.jpg';

for k = 1:numel(samplers)
    M = samplers(k);
    fprintf('\n===== %s =====\n', M.name);

    %% ---- pilot: ESS of arctan(X) over the step-size grid ----
    ess_grid = zeros(size(M.grid));  acc_grid = zeros(size(M.grid));
    for j = 1:numel(M.grid)
        rng(100 + j);
        [Z, acc] = mala_chains(M.lp, M.gl, x0, M.grid(j), N, R_pil);
        X = M.back(Z);
        e = zeros(R_pil, 1);
        for r = 1:R_pil, e(r) = computeESS(atan(X(:, r)), max_lag); end
        ess_grid(j) = mean(e);  acc_grid(j) = mean(acc);
        fprintf('  h = %6.2f   acceptance %.2f   mean ESS of arctan(X) %7.1f\n', M.grid(j), acc_grid(j), ess_grid(j));
    end
    [~, jbest] = max(ess_grid);  h = M.grid(jbest);
    fprintf('  -> selected h = %g (acceptance %.2f)\n', h, acc_grid(jbest));

    %% ---- single run: traceplots and ACF of arctan(X) ----
    rng(2026);
    [Z, acc] = mala_chains(M.lp, M.gl, x0, h, N, 1);
    X = M.back(Z);
    [ess, acf] = computeESS(atan(X), max_lag);
    fprintf('  single run: acceptance %.2f, ESS of arctan(X) %.0f of %d, ESS of 1{X>=5} %.0f\n', ...
            acc, ess, N, computeESS(double(X >= 5), max_lag));
    figure; plot(1:100, X(1:100), 'b');  xlabel('Iteration'); ylabel('X');
    saveas(gcf, fn.(M.tag).first);
    figure; plot(X, 'b');                xlabel('Iteration'); ylabel('X');
    saveas(gcf, fn.(M.tag).trace);
    figure; plot(0:max_lag, acf, '-o');  xlabel('Lag'); ylabel('Autocorrelation of arctan(X)');
    ylim([min(0, min(acf)) 1]);
    saveas(gcf, fn.(M.tag).acf);

    %% ---- R independent chains: squared relative error of P(X >= 5) ----
    rng(3026);
    Z = mala_chains(M.lp, M.gl, x0, h, N, R);
    X = M.back(Z);
    est = cumsum(X >= 5, 1) ./ (1:N)';
    sq  = ((est - p_true) / p_true).^2;           % N x R
    m   = mean(sq, 2);  se = std(sq, 0, 2) / sqrt(R);
    t   = (1:N)';
    figure; hold on;                              % mean over the R runs, +-2 standard errors
    fill([t; flipud(t)], [max(m - 2*se, 1e-4); flipud(m + 2*se)], [0.8 0.85 1], 'EdgeColor', 'none');
    plot(t, m, 'b', 'LineWidth', 1.5);
    set(gca, 'YScale', 'log');  ylim([1e-3 1e2]);   % common axes for the three methods
    xlabel('Iteration'); ylabel('Mean squared relative error of P(X \geq 5)');
    saveas(gcf, fn.(M.tag).err);
    q = [1000 5000 N];
    fprintf('  squared relative error at iterations %d / %d / %d: mean %.3f / %.3f / %.3f  (+- %.3f at %d)\n', ...
            q, m(q), 2*se(end), N);
    res.(M.tag) = struct('h', h, 'grid', M.grid, 'ess_grid', ess_grid, 'acc_grid', acc_grid, ...
                         'acc', acc, 'ess_atan', ess, 'mse', m, 'se', se);
end
save('results_cauchy_1d_mala.mat', 'res', 'p_true', 'N', 'R');
diary off;
