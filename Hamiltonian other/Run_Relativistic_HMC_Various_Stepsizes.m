% run_relativistic_hmc_mixed_lengths.m
% Compare Relativistic HMC for two total lengths (0.1 and 0.2)
% Target: pi(x) ∝ exp(-x^4)

clear; close all; clc;

% Parameters
N = 1000;
x0 = 5;

% Combinations
Ls = [2, 5, 2, 5];
hs = [0.05, 0.02, 0.10, 0.04];
colors = {'m','b','g','r'};

% Storage
samples_all = cell(4,1);
acc_rates = zeros(4,1);
labels = cell(4,1);

for k = 1:4
    L = Ls(k);
    h = hs(k);
    tau = L * h;
    fprintf('Running Relativistic_HMC with L=%d, h=%.3f (τ=%.2f)...\n', L, h, tau);

    [samples, acc_rate] = Relativistic_HMC(N, L, h, x0);
    samples_all{k} = samples;
    acc_rates(k) = acc_rate;
    labels{k} = sprintf('L=%d, h=%.3f (τ=%.2f, acc=%.2f)', L, h, tau, acc_rate);
end

% ---- Create figure ----
figure; hold on; box on;
title('Relativistic HMC traces for τ = 0.1 and τ = 0.2');
xlabel('Iteration');
ylabel('x');
xlim([0, 1500]);
ylim([-5, 5]);

% Plot each trace
for k = 1:4
    plot(1:N, samples_all{k}, colors{k}, 'LineWidth', 1.2, 'DisplayName', labels{k});
end

% ---- Overlay target density (rotated on right side) ----
xgrid = linspace(-4,4,500);
target_pdf = exp(-xgrid.^4);
target_pdf = target_pdf / trapz(xgrid, target_pdf); % normalize

% Place density between iteration 1020–1500
t_start = 1020;
t_end = 1500;
t_density = linspace(t_start, t_end, numel(xgrid));

target_scaled = (target_pdf / max(target_pdf)) * (t_end - t_start) * 0.8 + t_start;
plot(target_scaled, xgrid, 'k', 'LineWidth', 2, 'DisplayName', 'Target density');

legend('show', 'Location', 'best');

