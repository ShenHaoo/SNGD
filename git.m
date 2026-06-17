%% SNGD vs BDSNGD vs CVSS-BDSNGD
clear; close all; clc;

%% 1. Basic System Configuration
Fs = 2000;              % Sampling rate (Hz)
T = 5.0;                % Simulation duration (seconds)
N_samples = round(Fs * T); 

M_a = 2; M_v = 2; M = M_a + M_v; % 2 acoustic sources + 2 shakers = 4 secondary sources
K_a = 2; K_v = 2; K = K_a + K_v; % 2 microphones + 2 accelerometers = 4 error sensors

L = 64; Ls = 64; Delay_tap = 4;
N_states = M * L;

idx_mic = 1:K_a; idx_acc = K_a+1:K;
idx_spk = 1:M_a; idx_shk = M_a+1:M;

%% 2. Algorithm Parameter Settings
mu_sngd = 0.8; epsilon_sngd = 1e-6;         % SNGD
mu_bd = 0.1; epsilon_bd = 1e-6;             % BDSNGD
mu_min = 0.2; mu_max = 0.8; beta = 0.997; epsilon_auto = 1e-12; % CVSS-BDSNGD

P_corr = 0; E_power = 0; e_prev_vec = zeros(K, 1);

%% 3. Simulate Physical Environment
time = (0:N_samples-1)'/Fs;
x_rf = 2.0*sin(2*pi*100*time) + 1.2*sin(2*pi*150*time);
x_source = x_rf + 0.01*randn(N_samples, 1);

% Load secondary paths (S) and primary disturbances (D)
load("SP.mat"); 
S_hat = S_plant;

load("PP.mat");
D_measure = zeros(N_samples, K);
for k = 1:K
    D_measure(:, k) = filter(P_plant{k}, 1, x_source);
end

%% 4. Algorithm Initialization
buf_x = zeros(Ls, 1); buf_r = zeros(L, K, M);

W_sn = zeros(N_states, 1); Err_sn = zeros(N_samples, K);
W_bd = zeros(N_states, 1); Err_bd = zeros(N_samples, K);
W_mc = zeros(N_states, 1); Err_mc = zeros(N_samples, K);

%% 5. Core Processing Loop
for n = 1 : N_samples
    d_curr = D_measure(n, :)';
    buf_x = [x_rf(n); buf_x(1:end-1)];
    
    % Construct the global filtered reference matrix Xf_n
    Xf_n = zeros(N_states, K);
    for k = 1:K
        vec_k = [];
        for m = 1:M
            r_val = S_hat{k, m}' * buf_x;
            buf_r(:, k, m) = [r_val; buf_r(1:end-1, k, m)];
            vec_k = [vec_k; buf_r(:, k, m)];
        end
        Xf_n(:, k) = vec_k;
    end

    % --- Algorithm 1: SNGD ---
    e_sn = d_curr + Xf_n' * W_sn;
    Err_sn(n, :) = e_sn';
    dir_sn = (Xf_n * Xf_n' + epsilon_sngd * eye(N_states)) \ (Xf_n * e_sn);
    W_sn = W_sn - mu_sngd * dir_sn;

    % --- Algorithm 2: BDSNGD ---
    e_bd = d_curr + Xf_n' * W_bd;
    Err_bd(n, :) = e_bd';
    for j = 1:M
        idx = (j-1)*L+1 : j*L; R_j = Xf_n(idx, :);
        W_bd(idx) = W_bd(idx) - (mu_bd / (sum(R_j(:).^2) + epsilon_bd)) * (R_j * e_bd);
    end

    % --- Algorithm 3: CVSS-BDSNGD ---
    e_mc = d_curr + Xf_n' * W_mc;
    Err_mc(n, :) = e_mc';

    if n == 1
        P_corr = 0; E_power = norm(e_mc)^2;
    else
        P_corr = beta * P_corr + (1 - beta) * (e_mc' * e_prev_vec);
        E_power = beta * E_power + (1 - beta) * norm(e_mc)^2;
    end
    e_prev_vec = e_mc;
    
    rho = min(max(abs(P_corr) / (E_power + epsilon_auto), 0), 1);
    mu_n = mu_min + (mu_max - mu_min) * (3*rho^2 - 2*rho^3);
    
    for j = 1:M
        idx = (j-1)*L+1 : j*L; R_j = Xf_n(idx, :);
        W_mc(idx) = W_mc(idx) - (mu_n / (sum(R_j(:).^2) + epsilon_bd)) * (R_j * e_mc);
    end
end

%% 6. Plot
iter = (1:N_samples)';
titles = {'Mic 1 (Acoustic)', 'Mic 2 (Acoustic)', 'Acc 1 (Vibration)', 'Acc 2 (Vibration)'};

figure('Name', 'Time-Domain Residual Errors');
for k = 1:K
    subplot(2, 2, k);
    plot(iter, D_measure(:, k)); hold on;
    plot(iter, Err_sn(:, k));
    plot(iter, Err_bd(:, k));
    plot(iter, Err_mc(:, k));
    
    title(titles{k});
    xlabel('Iterations'); ylabel('Amplitude');
    grid on; axis tight;
    
    if k == 1
        legend('Primary Noise', 'SNGD', 'BDSNGD', 'CVSS-BDSNGD');
    end
end