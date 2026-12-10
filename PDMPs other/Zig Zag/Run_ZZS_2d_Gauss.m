%% Bouncy Particle Sampler demo for 2D correlated Gaussian
clear; clc; close all;

%% --- Parameters ---
N        = 1e4;          % number of events (bounces + refreshes)
x0       = [4; 5];       % initial position
lambda   = 0.66;         % refresh rate
delta_t  = 1.0;          % time interval between stored samples

%% --- Run BPS ---
[X, V, T] = ZZ_2d_Gauss(N, x0, lambda);

%% --- Reconstruct continuous trajectory at uniform time intervals ---
tmax = T(end);
tgrid = 0:delta_t:tmax;
samples = zeros(2, numel(tgrid));

x = x0;
v = V(:,1);
t_prev = 0;
k = 1;  % index for tgrid

for i = 1:N
    dt = T(i) - t_prev;
    while k <= numel(tgrid) && tgrid(k) <= T(i)
        tau = tgrid(k) - t_prev;
        samples(:,k) = x + v * tau;
        k = k + 1;
    end
    % move to next event
    x = X(:,i);
    v = V(:,i);
    t_prev = T(i);
    if k > numel(tgrid), break; end
end

%% --- Function to compute Gaussian potential U(x) ---
Sigma = [1 0.8; 0.8 1];
invSigma = inv(Sigma);
U = @(x) 0.5 * (invSigma(1,1)*x(1,:).^2 + ...
                 2*invSigma(1,2)*x(1,:).*x(2,:) + ...
                 invSigma(2,2)*x(2,:).^2);

%% --- 1. Histogram of first coordinate ---
figure('Name','Histogram of x_1','Position',[200 200 500 400]);
hold on;

% Blue histogram of BPS samples
histogram(samples(1,:), 'Normalization','pdf', ...
    'FaceColor','b', 'EdgeColor','none');

% Red overlay of standard normal pdf
xx = linspace(-4,4,200);
pdfN = (1/sqrt(2*pi)) * exp(-0.5 * xx.^2);
plot(xx, pdfN, 'r-', 'LineWidth',1.5);

xlabel('x_1'); ylabel('Density');
legend('First coordinate Samples','Target marginal','Location','best');
grid on; box on;

%% --- 2. Scatter plot for first 100 events ---
num_iter = min(100, N);  % first 100 events
figure('Name','Trajectory and samples (first 100 events)','Position',[800 200 500 400]);
hold on;

% Grid for contours
[xg, yg] = meshgrid(linspace(-4,4,100), linspace(-4,4,100));
Xgrid = [xg(:)'; yg(:)'];
Uvals = reshape(U(Xgrid), size(xg));
contour(xg, yg, Uvals, 0.5:0.5:6, 'LineColor',[0.8 0.8 0.8]);

% Plot trajectory connecting the first 100 events
plot([x0(1), X(1,1:num_iter)], [x0(2), X(2,1:num_iter)], 'b-', 'LineWidth',1);

% Overlay sampled points at uniform times within first 100 events
idx = tgrid <= T(num_iter);
scatter(samples(1,idx), samples(2,idx), 25, 'r', 'filled');

axis equal;
xlabel('x_1'); ylabel('x_2');
box on; grid on;

%% --- 3. Scatter plot / trajectory only (first 100 events, no red points)
num_iter = min(100, N);  % first 100 events
figure('Name','Trajectory only (first 100 events)','Position',[1100 200 500 400]);
hold on;

% Grid for potential contours
[xg, yg] = meshgrid(linspace(-4,4,100), linspace(-4,4,100));
Xgrid = [xg(:)'; yg(:)'];
Uvals = reshape(U(Xgrid), size(xg));
contour(xg, yg, Uvals, 0.5:0.5:6, 'LineColor',[0.8 0.8 0.8]);

% Plot trajectory connecting the first 100 events
plot([x0(1), X(1,1:num_iter)], [x0(2), X(2,1:num_iter)], 'b-', 'LineWidth',1);

axis equal;
xlabel('x_1'); ylabel('x_2');
box on; grid on;

