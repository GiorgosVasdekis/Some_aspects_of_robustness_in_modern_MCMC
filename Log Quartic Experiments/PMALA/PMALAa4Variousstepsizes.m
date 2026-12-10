%% Proximal MALA on the log-quartic target pi(x) propto exp(-x^4), d = 1,
%% for four step-sizes, in the format of MALAa4Variousstepsizes.m
%% (Figure fig:MALA.stepsizes). Produces PMALA_traceplots_various_stepsizes_x4.jpg.
%
% P-MALA (lambda = h): proposal  x' = prox_{h U}(x) + sqrt(2h) xi,  with
%   prox_{h U}(x) = argmin_y { y^4 + (x - y)^2 / (2h) },  i.e. the root of
%   y + 4 h y^3 = x  (unique, since the map is increasing); this is the
%   implicit Euler step for the drift -4 x^3. Accept/reject with respect to
%   pi, so the chain is exactly pi-invariant.
% Paper convention: MALA would propose x + h grad log pi(x) + sqrt(2h) xi.
clear; close all; clc; diary off;
cd(fileparts(mfilename('fullpath')));
if exist('pmala_quartic_output.txt', 'file'), delete('pmala_quartic_output.txt'); end
diary('pmala_quartic_output.txt');

N  = 1000;
x0 = 4;
h_values = [0.0001, 0.001, 0.01, 0.1];
colors = {'r', 'g', 'b', 'm'};
labels = {'h = 0.0001', 'h = 0.001', 'h = 0.01', 'h = 0.1'};
log_pi = @(x) -x.^4;

X = zeros(numel(h_values), N);
for i = 1:numel(h_values)
    h = h_values(i);
    rng(2026);                            % same seed for every step-size
    x = x0;  acc = 0;
    for n = 1:N
        m  = prox_quartic(x, h);
        xp = m + sqrt(2*h) * randn;
        mp = prox_quartic(xp, h);
        log_alpha = log_pi(xp) - log_pi(x) - (x - mp)^2 / (4*h) + (xp - m)^2 / (4*h);
        if log(rand) < log_alpha, x = xp;  acc = acc + 1; end
        X(i, n) = x;
    end
    fprintf('h = %g: acceptance rate %.3f, mean |x| over the last 500 iterations %.3f (target: %.3f)\n', ...
            h, acc / N, mean(abs(X(i, 501:end))), 0.4889);
end

%% ---- figure: traceplots with the target density on the right ----
figure; hold on;
for i = 1:numel(h_values)
    plot(1:N, X(i, :), 'Color', colors{i}, 'DisplayName', labels{i});
end
xlabel('Iteration'); ylabel('x');
legend('Location', 'southwest');
target_pdf = @(x) exp(-x.^4) / 1.8128;    % normalising constant: 2 Gamma(5/4)
x_vals = linspace(-4, 4, 400);
scaled_pdf = target_pdf(x_vals) * N * 0.8;
x_shift = N + 100;
plot(scaled_pdf + x_shift, x_vals, 'k', 'LineWidth', 2, 'HandleVisibility', 'off');
text(x_shift + max(scaled_pdf) + 10, 0, '\pi(x)', 'FontSize', 12);
xlim([0, x_shift + max(scaled_pdf) + 50]);  ylim([-5, 5]);
saveas(gcf, 'PMALA_traceplots_various_stepsizes_x4.jpg');
save('results_pmala_quartic.mat', 'X', 'h_values', 'N', 'x0');
diary off;

%% ------------------------------------------------------------------------
function y = prox_quartic(x, h)
% Root of y + 4 h y^3 = x by Newton's method (the map is increasing and
% convex for y > 0, so Newton from a point beyond the root converges
% monotonically; we start from the root of the linearised equation and
% iterate to machine precision).
    y = x / (1 + 12 * h * x^2);
    for it = 1:60
        f  = y + 4*h*y^3 - x;
        y  = y - f / (1 + 12*h*y^2);
        if abs(f) < 1e-14 * max(1, abs(x)), break; end
    end
end
