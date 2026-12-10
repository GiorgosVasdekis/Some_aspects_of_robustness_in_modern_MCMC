%% Zig-Zag sampler demo for high-dimensional truncated Gaussian
clear; clc; close all;

%% --- Parameters ---
d       = 1e4;          % dimension
N       = 1e6;          % number of events
x0      = 0.5 * ones(d,1);  % initial position
delta_t = 0.00001;          % time spacing between stored samples

fprintf('Running Zig-Zag for truncated Gaussian in %dD...\n', d);

%% --- Run Zig-Zag Sampler ---
[x1, v1, T] = ZZ_truncated_Gauss_FirstCoord(N, x0);

%% --- Reconstruct trajectory of first coordinate at regular times ---
tmax = T(end);
tgrid = 0:delta_t:tmax;
samples = zeros(size(tgrid));

x = x0(1);
v = v1(1);
t_prev = 0;
k = 1;

for i = 1:N
    dt = T(i) - t_prev;
    while k <= numel(tgrid) && tgrid(k) <= T(i)
        tau = tgrid(k) - t_prev;
        samples(k) = x + v * tau;
        k = k + 1;
    end
    % Move to next event
    x = x1(i);
    v = v1(i);
    t_prev = T(i);
    if k > numel(tgrid)
        break;
    end
end

%% --- 1. Histogram of first coordinate ---
figure('Name','Histogram of x_1','Position',[200 200 500 400]);
hold on;

% Histogram of samples
histogram(samples, 'Normalization','pdf', 'FaceColor',[0.2 0.6 0.9], 'EdgeColor','none');

% Target truncated Gaussian density
xx = linspace(-1.2, 1.2, 300);
norm_const = 0.5*(erf(1/sqrt(2)) - erf(-1/sqrt(2)));  % normalization for truncation
pdf_trunc = (exp(-0.5*xx.^2) .* (abs(xx) <= 1)) / (sqrt(2*pi)*norm_const);

plot(xx, pdf_trunc, 'r-', 'LineWidth', 2);
xlabel('x_1');
ylabel('Density');
legend('Zig-Zag samples','Target','Location','northeast');
grid on; box on;

%% --- 2. Trace plot of first coordinate over time ---
figure('Name','Trace of first coordinate','Position',[800 200 500 400]);
plot(tgrid, samples, 'b-', 'LineWidth', 1);
xlabel('Time');
ylabel('x_1');
grid on; box on;

fprintf('Done!\n');
