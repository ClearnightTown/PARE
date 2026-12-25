classdef PERC_AR_ZP < ALGORITHM
% <2026> <multi/many> <real/integer/label/binary/permutation> <constrained/none>
% Implementation identifier retained for compatibility with archived runs.
%
% PARE study implementation. See README.md for the run labels and assumptions.

    methods
        function main(Algorithm, Problem)
            M = Problem.M;
            N = Problem.N;
            cfg.M          = M;
            cfg.N          = N;
            cfg.alphaStart = 1.00;
            cfg.alphaE     = 1.0 / (4.0 * double(max(2, M)));
            cfg.qBound     = 100.0 * (1.0 - 1.0 / (2.0 * double(max(2, M))));
            cfg.epsScale   = 1.0 / double(max(10, N));
            cfg.schedP     = max(2.0, sqrt(double(M)));

            dHatEMA = double(max(1, M - 1));

            S = Problem.Initialization();
            [S, sFront, sPot, zMin, span, dHatNow] = selectSurvivalZP(S, N, cfg.alphaStart, cfg);
            dHatEMA = 0.80 * dHatEMA + 0.20 * dHatNow;
            [E, ePot] = updateArchiveZP(S, [], N, zMin, span, cfg);

            while Algorithm.NotTerminated(S)
                prog    = min(1, max(0, Problem.FE / max(1, Problem.maxFE)));
                aEndEff = 0.5 / sqrt(max(3.0, 1.0 + dHatEMA));
                alphaT  = cfg.alphaStart - (cfg.alphaStart - aEndEff) * (prog ^ cfg.schedP);

                Parents   = buildMatingPoolZP(S, sFront, sPot, E, ePot, N, zMin, span);
                Offspring = OperatorGA(Problem, Parents);

                [S, sFront, sPot, zMin, span, dHatNow] = selectSurvivalZP([S, Offspring], N, alphaT, cfg);
                dHatEMA = 0.85 * dHatEMA + 0.15 * dHatNow;
                [E, ePot] = updateArchiveZP([E, S, Offspring], S, N, zMin, span, cfg);
            end
        end
    end
end

function [PopNext, FrontNext, PotNext, zMin, span, dHat] = selectSurvivalZP(Pop, N, alpha, cfg)
    ObjsRaw = real(Pop.objs);
    ConsRaw = real(Pop.cons);
    L  = length(Pop);
    CV = sum(max(0, ConsRaw), 2);

    if L <= N
        [FrontNo, ~] = NDSort(round(ObjsRaw, 12), ConsRaw, L);
        FrontNo = FrontNo(:);
        [zMin, span] = estimateBoundsZP(ObjsRaw, FrontNo == 1, CV, cfg);
        Y = (ObjsRaw - zMin) ./ span;
        [K, dHat] = harmonicRieszKernelZP(Y, alpha, cfg);
        PopNext   = Pop;
        FrontNext = FrontNo';
        PotNext   = sum(K, 2)';
        return;
    end

    [FrontNo, MaxFNo] = NDSort(round(ObjsRaw, 12), ConsRaw, N);
    FrontNo = FrontNo(:);
    [zMin, span] = estimateBoundsZP(ObjsRaw, FrontNo == 1, CV, cfg);

    PoolIdx = find(FrontNo <= MaxFNo);
    PoolPop = Pop(PoolIdx);
    PoolFNo = FrontNo(PoolIdx);
    PoolObj = ObjsRaw(PoolIdx, :);
    Lp      = numel(PoolIdx);

    Y = (PoolObj - zMin) ./ span;
    [K, dHat] = harmonicRieszKernelZP(Y, alpha, cfg);

    locked = (PoolFNo < MaxFNo);
    locked = locked(:);

    active = true(Lp, 1);
    pot    = sum(K, 2);
    nRem   = Lp - N;
    for step = 1:nRem
        candPot = pot;
        candPot(~active | locked) = -inf;
        [~, worst] = max(candPot);
        if ~isfinite(candPot(worst))
            rem = find(active);
            worst = rem(end);
        end
        active(worst) = false;
        pot = pot - K(:, worst);
    end

    PopNext   = PoolPop(active);
    FrontNext = PoolFNo(active)';
    PotNext   = pot(active)';
end

function [K, dHat] = harmonicRieszKernelZP(Y, alpha, cfg)
    [L, M] = size(Y);
    dHat   = double(max(1, M - 1));
    if L <= 1
        K = zeros(L, L);
        return;
    end

    if L >= 4
        sumY   = sum(max(0, Y), 2);
        inCore = sumY <= prctile(sumY, 80);
        if sum(inCore) < 4
            inCore = true(L, 1);
        end
        Yc     = Y(inCore, :);
        Yc     = Yc - mean(Yc, 1);
        C      = Yc' * Yc;
        trC    = trace(C);
        normF2 = sum(C(:) .^ 2);
        if normF2 > 1e-16 && isfinite(trC) && isfinite(normF2)
            dHat = max(1.0, min(double(max(1, M - 1)), (trC * trC) / normF2));
        end
    end

    Y2   = sum(Y .^ 2, 2);
    D2eu = max(0, Y2 + Y2' - 2 * (Y * Y'));

    if alpha <= 0
        D2 = D2eu;
    else
        P = zeros(L, L);
        for m = 1:M
            ym = Y(:, m);
            pm = max(0, ym' - ym);
            P  = P + pm .* pm;
        end
        if alpha >= 1
            D2 = P;
        else
            Nmat = max(0, D2eu - P);
            D2   = (P .* D2eu) ./ max(P + alpha * Nmat, 1e-16);
        end
    end

    D2(1:L+1:end) = inf;
    nnD2 = min(D2, [], 2);
    pos  = nnD2(isfinite(nnD2) & nnD2 > 0);
    if isempty(pos)
        medD2 = 1.0;
    else
        medD2 = median(pos);
    end
    eps2 = max(1e-12, cfg.epsScale * medD2);

    K = medD2 ./ (D2 + eps2);
    K(~isfinite(K)) = 0;
    K(1:L+1:end)    = 0;
end

function [E, ePot] = updateArchiveZP(Cand, Sref, N, zMin, span, cfg)
    ObjsRaw = real(Cand.objs);
    ConsRaw = real(Cand.cons);
    [Cand, ObjsRaw, ConsRaw] = deduplicateZP(Cand, ObjsRaw, ConsRaw);

    CV = sum(max(0, ConsRaw), 2);
    if any(CV == 0)
        keepFeas = (CV == 0);
        Cand     = Cand(keepFeas);
        ObjsRaw  = ObjsRaw(keepFeas, :);
        ConsRaw  = ConsRaw(keepFeas, :);
    end
    if isempty(Cand)
        E = Sref;
        ePot = zeros(1, length(E));
        return;
    end

    [FrontNo, ~] = NDSort(round(ObjsRaw, 12), ConsRaw, inf);
    FrontNo = FrontNo(:);
    Y      = (ObjsRaw - zMin) ./ span;
    qGate  = cfg.qBound;
    resTol = 1.0 / sqrt(double(max(4, N)));

    if ~isempty(Sref)
        YS     = (real(Sref.objs) - zMin) ./ span;
        sumLim = (1.0 + resTol) * prctile(sum(max(0, YS), 2), qGate);
        maxLim = (1.0 + 2.0 * resTol) * max(1.0, prctile(max(YS, [], 2), qGate));
    else
        sumLim = prctile(sum(max(0, Y), 2), qGate);
        maxLim = 1.0 + 2.0 * resTol;
    end

    sumY   = sum(max(0, Y), 2);
    inGate = (FrontNo == 1) & (sumY <= sumLim) & (max(Y, [], 2) <= maxLim);
    if sum(inGate) < 2
        [~, ord] = sortrows([FrontNo, max(Y, [], 2), sumY]);
        cap = min(length(Cand), 4);
        inGate(:) = false;
        inGate(ord(1:cap)) = true;
    end

    Cand = Cand(inGate);
    Y    = Y(inGate, :);
    L    = length(Cand);

    maxPool = 2 * N;
    if L > maxPool
        [~, ord] = sort(sum(max(0, Y), 2), 'ascend');
        Cand = Cand(ord(1:maxPool));
        Y    = Y(ord(1:maxPool), :);
        L    = maxPool;
    end

    K0 = harmonicRieszKernelZP(Y, cfg.alphaE, cfg);
    if L <= N
        E    = Cand;
        ePot = sum(K0, 2)';
        return;
    end

    active = true(L, 1);
    pot    = sum(K0, 2);
    for step = 1:(L - N)
        candPot = pot;
        candPot(~active) = -inf;
        [~, worst] = max(candPot);
        active(worst) = false;
        pot = pot - K0(:, worst);
    end
    E    = Cand(active);
    ePot = pot(active)';
end

function Parents = buildMatingPoolZP(S, sFront, sPot, E, ePot, N, zMin, span)
    nPairs = max(1, floor(N / 2));
    CV_S   = sum(max(0, real(S.cons)), 2)';
    p1Idx  = TournamentSelection(2, nPairs, CV_S, sFront, sPot);

    if length(E) >= 2
        YS  = (real(S.objs) - zMin) ./ span;
        YE  = (real(E.objs) - zMin) ./ span;
        YS2 = sum(YS .^ 2, 2);
        D2S = max(0, YS2 + YS2' - 2 * (YS * YS'));
        D2S(1:size(D2S,1)+1:end) = inf;
        nnS  = min(D2S, [], 2);
        posS = nnS(isfinite(nnS) & nnS > 0);
        if isempty(posS), lS2 = 1.0; else, lS2 = median(posS); end

        D2ES   = max(0, sum(YE .^ 2, 2) + YS2' - 2 * (YE * YS'));
        dES2   = min(D2ES, [], 2);
        wNov   = sum(dES2 ./ (dES2 + max(lS2, 1e-12)));
        rhoEff = wNov / (double(N) + wNov);

        useE   = rand(1, nPairs) < rhoEff;
        nFromE = sum(useE);
        nFromS = nPairs - nFromE;
        P2     = S(ones(1, nPairs));
        if nFromS > 0
            idxS = TournamentSelection(2, nFromS, CV_S, sFront, sPot);
            P2(~useE) = S(idxS);
        end
        if nFromE > 0
            idxE = TournamentSelection(2, nFromE, ePot);
            P2(useE) = E(idxE);
        end
        Parents = [S(p1Idx), P2];
    else
        p2Idx   = TournamentSelection(2, nPairs, CV_S, sFront, sPot);
        Parents = [S(p1Idx), S(p2Idx)];
    end
end

function [zMin, span] = estimateBoundsZP(Objs, f1Mask, CV, cfg)
    f1Mask = logical(f1Mask(:));
    feas   = (CV(:) == 0);
    if any(feas & f1Mask)
        Ref = Objs(feas & f1Mask, :);
    elseif any(f1Mask)
        Ref = Objs(f1Mask, :);
    else
        Ref = Objs;
    end

    zMin    = min(Ref, [], 1);
    Shifted = max(0, Ref - zMin);
    if size(Shifted, 1) <= 1
        span = max(max(Objs, [], 1) - min(Objs, [], 1), 1e-6);
        return;
    end

    qVal = prctile(Shifted, cfg.qBound, 1);
    if size(qVal, 1) > 1, qVal = qVal(1, :); end
    preScale = max(qVal, 1e-6);
    Snorm    = Shifted ./ preScale;

    extIdx  = findASFExtremesZP(Snorm);
    spanASF = max(Shifted(extIdx, :), [], 1);
    rawSpan = max(spanASF, qVal);

    zeroMask = rawSpan <= 1e-10;
    if any(zeroMask)
        fullMax = max(Shifted(:, zeroMask), [], 1);
        if any(~zeroMask)
            medScale = max([median(rawSpan(~zeroMask)), 1e-6]);
        else
            medScale = max([median(fullMax), 1e-6]);
        end
        rawSpan(zeroMask) = min(fullMax, 10 * medScale);
    end

    maxScale = max([rawSpan, 1e-6]);
    span = max(rawSpan, 1e-6 * maxScale);
end

function extIdx = findASFExtremesZP(Y)
    [L, M] = size(Y);
    if L <= M
        extIdx = (1:L)';
        return;
    end
    extIdx = zeros(M, 1);
    for m = 1:M
        w = repmat(1e-4, 1, M);
        w(m) = 1.0;
        asf = max(Y ./ w, [], 2);
        [~, ord] = sortrows([asf, sum(Y .^ 2, 2)]);
        extIdx(m) = ord(1);
    end
    extIdx = unique(extIdx);
end

function [Pop, Objs, Cons] = deduplicateZP(Pop, Objs, Cons)
    if length(Pop) <= 1, return; end
    z0  = min(Objs, [], 1);
    sp  = max(max(Objs, [], 1) - z0, 1e-12);
    key = round(((Objs - z0) ./ sp) * 1e8);
    [~, ia] = unique(key, 'rows', 'stable');
    if numel(ia) < length(Pop)
        Pop  = Pop(ia);
        Objs = Objs(ia, :);
        Cons = Cons(ia, :);
    end
end
