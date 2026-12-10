function [X, V, T] = BPS_2d_Gauss(N, x0, lambda)
% BPS_GAUSSIAN_UNITSPHERE  Bouncy Particle Sampler for 2D Gaussian target
% with velocities constrained to the unit circle (|v| = 1).
%
%   [X, V, T] = bps_gaussian_unitsphere(N, x0, lambda)
%
% Inputs:
%   N      - number of direction switches (bounces + refreshes)
%   x0     - 2x1 starting point
%   lambda - refresh rate (>=0)
%
% Outputs:
%   X  - 2 x N positions after each event
%   V  - 2 x N unit velocities after each event
%   T  - 1 x N cumulative event times

Sigma = [1 0.8; 0.8 1];
invSigma = inv(Sigma);

% Initialize state
x = x0(:);
v = randn(2,1); v = v / norm(v);
t = 0;

X = zeros(2, N);
V = zeros(2, N);
T = zeros(1, N);

for i = 1:N
    grad0 = invSigma * x;
    c = v' * grad0;
    d = v' * (invSigma * v);  % strictly positive

    E = -log(rand);  % Exp(1)
    
    % Compute bounce time analytically
    if c >= 0
        tau_b = (-c + sqrt(c^2 + 2*d*E)) / d;
    else
        t0 = -c / d;
        tau_b = t0 + sqrt(2*E / d);
    end
    
    % Refresh time
    if lambda > 0
        tau_r = -log(rand) / lambda;
    else
        tau_r = inf;
    end
    
    % Determine next event
    if tau_b < tau_r
        % Bounce
        dt = tau_b;
        x = x + v * dt;
        grad = invSigma * x;
        v = v - 2 * (v' * grad) / (grad' * grad) * grad;  % reflect
        t = t + dt;
    else
        % Refresh
        dt = tau_r;
        x = x + v * dt;
        v = randn(2,1); v = v / norm(v);
        t = t + dt;
    end
    
    X(:,i) = x;
    V(:,i) = v;
    T(i) = t;
end

end
