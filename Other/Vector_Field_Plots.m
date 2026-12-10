% Separate figures for MALA, Truncated MALA, and Tamed MALA
% with square [-10,10]^2
clc; clear; close all;

%% Parameters
h = 0.1; R = 10;         % step size and truncation
n = 25; m = 300;         % arrow grid and fine grid for background
xlim_plot = [-10, 10];    % plot limits

%% Fine grid for background (log pi)
xvec = linspace(xlim_plot(1), xlim_plot(2), m);
[X1f, X2f] = meshgrid(xvec, xvec);
logpi = -X1f.^4 - X2f.^4 - 5*X1f.*X2f;  % log-density

%% Coarse grid for arrows / markers
x1a = linspace(xlim_plot(1), xlim_plot(2), n);
x2a = linspace(xlim_plot(1), xlim_plot(2), n);
[X1, X2] = meshgrid(x1a, x2a);

%% Gradients on coarse grid
grad1 = -4*X1.^3 - 5*X2;
grad2 = -4*X2.^3 - 5*X1;

%% Drifts
d1x = h * grad1;                               % MALA
d1y = h * grad2;

d2x = h * arrayfun(@(t) min(R,max(-R,t)), grad1); % Truncated MALA
d2y = h * arrayfun(@(t) min(R,max(-R,t)), grad2);

d3x = h * (grad1 ./ (1 + h*abs(grad1)));       % Tamed MALA
d3y = h * (grad2 ./ (1 + h*abs(grad2)));

%% Drift magnitudes
mag1 = sqrt(d1x.^2 + d1y.^2);
mag2 = sqrt(d2x.^2 + d2y.^2);
mag3 = sqrt(d3x.^2 + d3y.^2);

%% Normalize directions for arrows
epsv = 1e-12;
u1x = d1x ./ (mag1 + epsv); u1y = d1y ./ (mag1 + epsv);
u2x = d2x ./ (mag2 + epsv); u2y = d2y ./ (mag2 + epsv);
u3x = d3x ./ (mag3 + epsv); u3y = d3y ./ (mag3 + epsv);

%% Nonlinear scaling for arrow lengths
L = 0.8;  % maximum display length (slightly longer for larger domain)
c = 5;    % controls saturation of large drifts (larger for [-10,10]^2)

scale1 = (mag1 ./ (mag1 + c)) * L;
scale2 = (mag2 ./ (mag2 + c)) * L;
scale3 = (mag3 ./ (mag3 + c)) * L;

U1 = u1x .* scale1; V1 = u1y .* scale1;
U2 = u2x .* scale2; V2 = u2y .* scale2;
U3 = u3x .* scale3; V3 = u3y .* scale3;

%% Plot MALA in separate figure
figure('Name','MALA Drift','NumberTitle','off');
imagesc(xvec, xvec, logpi'); axis xy; hold on;
colormap(parula); colorbar;
quiver(X1, X2, U1, V1, 0, 'k', 'LineWidth', 0.9);
axis equal tight; xlim(xlim_plot); ylim(xlim_plot);
title('MALA: nonlinear arrow scaling [-10,10]^2');
xlabel('x_1'); ylabel('x_2');

%% Plot Truncated MALA in separate figure
figure('Name','Truncated MALA Drift','NumberTitle','off');
imagesc(xvec, xvec, logpi'); axis xy; hold on;
colormap(parula); colorbar;
quiver(X1, X2, U2, V2, 0, 'k', 'LineWidth', 0.9);
axis equal tight; xlim(xlim_plot); ylim(xlim_plot);
title('Truncated MALA (R=10): nonlinear scaling [-10,10]^2');
xlabel('x_1'); ylabel('x_2');

%% Plot Tamed MALA in separate figure
figure('Name','Tamed MALA Drift','NumberTitle','off');
imagesc(xvec, xvec, logpi'); axis xy; hold on;
colormap(parula); colorbar;
quiver(X1, X2, U3, V3, 0, 'k', 'LineWidth', 0.9);
axis equal tight; xlim(xlim_plot); ylim(xlim_plot);
title('Tamed MALA: nonlinear arrow scaling [-10,10]^2');
xlabel('x_1'); ylabel('x_2');

