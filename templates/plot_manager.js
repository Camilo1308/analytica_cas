/**
 * PlotManager — Sistema di grafici avanzato per Analytica CAS
 * 
 * Funzionalità (Proposta D):
 *   - Modern UI con palette coordinata
 *   - Toolbar flottante (crosshair, marker, derivata, integrale, zoom, fullscreen, export)
 *   - Crosshair con coordinate live
 *   - Marker cliccabili
 *   - Rangeslider
 *   - Slider parametri dinamici (a, b, c, ...)
 *   - Animazione parametri
 *   - Multi-curva (overlay)
 *   - Derivata visiva (tangente in un punto)
 *   - Integrale visivo (area sotto la curva)
 *   - Export SVG/PNG/copia appunti
 *   - Tabella punti
 *   - Dark mode coerente
 * 
 * Uso:
 *   PlotManager.render(plotData);   // sostituisce renderPlot()
 *   PlotManager.init();             // da chiamare al load
 */

const PlotManager = (() => {
    'use strict';

    // =========================================================================
    // STATO INTERNO
    // =========================================================================
    const state = {
        // Modalità attive
        crosshairEnabled: false,
        markerModeEnabled: false,
        derivativeVisible: false,
        integralVisible: false,
        fullscreen: false,
        
        // Dati del grafico corrente
        currentData: null,
        currentConfig: null,
        plotDiv: null,
        
        // Multi-curva (overlay)
        multiCurves: [],
        
        // Slider parametri
        params: {},           // { 'a': { value: 1, min: -5, max: 5, step: 0.1 }, ... }
        animationRunning: false,
        animationFrame: null,
        
        // Marker aggiunti manualmente
        markers: [],
        
        // Punto per derivata/integrale
        refPoint: null,
        
        // Palette colori modern
        palette: [
            '#0ea5e9',  // sky blue
            '#8b5cf6',  // violet
            '#10b981',  // emerald
            '#f59e0b',  // amber
            '#ef4444',  // red
            '#ec4899',  // pink
            '#14b8a6',  // teal
            '#f97316',  // orange
        ],
        
        // Configurazione
        config: {
            defaultHeight: 500,
            transitionDuration: 300,
            markerSize: 10,
            crosshairColor: '#0ea5e9',
            derivativeColor: '#ef4444',
            integralColor: 'rgba(16, 185, 129, 0.25)',
            refPointColor: '#f59e0b',
        },
    };

    // =========================================================================
    // INIZIALIZZAZIONE
    // =========================================================================
    function init() {
        state.plotDiv = document.getElementById('plot-container');
        if (!state.plotDiv) {
            console.warn('[PlotManager] plot-container non trovato');
            return;
        }
        
        // Inizializza eventi
        setupEventListeners();
        
        // Applica stato iniziale UI
        updateToolbarState();
        
        console.log('[PlotManager] Inizializzato');
    }

    function setupEventListeners() {
        const wrapper = document.getElementById('plot-wrapper');
        if (!wrapper) return;
        
        // Mouse move sul grafico (crosshair)
        wrapper.addEventListener('mousemove', handleMouseMove);
        wrapper.addEventListener('mouseleave', handleMouseLeave);
        
        // Click sul grafico (marker / refPoint)
        wrapper.addEventListener('click', handlePlotClick);
        
        // Tasto ESC per chiudere fullscreen
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && state.fullscreen) {
                toggleFullscreen();
            }
        });
        
        // Resize per fullscreen
        window.addEventListener('resize', () => {
            if (state.fullscreen && state.plotDiv) {
                Plotly.Plots.resize(state.plotDiv);
            }
        });
    }

    // =========================================================================
    // RENDER PRINCIPALE
    // =========================================================================
    function render(plotData) {
        if (!state.plotDiv) {
            state.plotDiv = document.getElementById('plot-container');
        }
        if (!state.plotDiv) return;
        
        if (!plotData) {
            state.plotDiv.innerHTML = 
                '<div style="text-align:center;padding:50px;color:#94a3b8;">' +
                'Nessun dato disponibile</div>';
            return;
        }
        
        // Salva per riferimento
        state.currentData = plotData;
        
        // Rileva parametri nell'espressione
        detectParameters(plotData);
        
        // Determina il tipo di grafico
        if (plotData.is_3d && plotData.z) {
            render3D(plotData);
        } else if (plotData.is_pde_animation) {
            renderPDEAnimation(plotData);
        } else if (plotData.multi_trace && plotData.traces) {
            renderMultiTrace(plotData);
        } else if (plotData.x && plotData.y_orig) {
            render2DSimple(plotData);
        } else {
            state.plotDiv.innerHTML = 
                '<div style="text-align:center;padding:50px;color:#94a3b8;">' +
                'Nessun dato disponibile</div>';
        }
        
        // Aggiorna toolbar
        updateToolbarState();
        
        // Se ci sono parametri, mostra il pannello slider
        if (Object.keys(state.params).length > 0) {
            showParamSliders();
        } else {
            hideParamSliders();
        }
    }

    // =========================================================================
    // RENDER 2D SINGOLA CURVA
    // =========================================================================
    function render2DSimple(data) {
        const isDark = document.body.classList.contains('dark-mode');
        const theme = getTheme(isDark);
        
        Plotly.purge(state.plotDiv);
        
        // Dati validi
        const validX = [];
        const validY = [];
        for (let i = 0; i < data.x.length; i++) {
            const xv = data.x[i];
            const yv = data.y_orig[i];
            if (typeof xv === 'number' && typeof yv === 'number' 
                && isFinite(xv) && isFinite(yv)) {
                validX.push(xv);
                validY.push(yv);
            }
        }
        
        if (validX.length === 0) {
            state.plotDiv.innerHTML = 
                '<div style="text-align:center;padding:50px;color:#94a3b8;">' +
                'Nessun punto valido</div>';
            return;
        }
        
        // Traccia principale
        const mainColor = state.palette[0];
        const traces = [{
            x: validX,
            y: validY,
            type: 'scatter',
            mode: 'lines',
            name: data.name || 'f(x)',
            line: {
                color: mainColor,
                width: 2.5,
                shape: 'spline',
                smoothing: 0.5,
            },
            hovertemplate: 
                '<b>x</b>: %{x:.4f}<br>' +
                '<b>y</b>: %{y:.4f}<br>' +
                '<extra></extra>',
            fill: 'tozeroy',
            fillcolor: hexToRgba(mainColor, 0.08),
        }];
        
        // Aggiungi marker manuali
        if (state.markers.length > 0) {
            traces.push({
                x: state.markers.map(m => m.x),
                y: state.markers.map(m => m.y),
                type: 'scatter',
                mode: 'markers+text',
                name: 'Marker',
                marker: {
                    color: theme.accent,
                    size: state.config.markerSize,
                    symbol: 'circle',
                    line: { color: 'white', width: 2 },
                },
                text: state.markers.map(m => `(${m.x.toFixed(2)}, ${m.y.toFixed(2)})`),
                textposition: 'top center',
                textfont: { size: 10, color: theme.text },
                hovertemplate: '<b>Marker</b><br>x: %{x:.4f}<br>y: %{y:.4f}<extra></extra>',
            });
        }
        
        // Derivata visiva
        if (state.derivativeVisible && state.refPoint) {
            const derivativeTrace = computeDerivativeTrace(validX, validY, state.refPoint);
            if (derivativeTrace) {
                traces.push(derivativeTrace.trace);
            }
        }
        
        // Integrale visivo
        if (state.integralVisible && state.refPoint) {
            const integralTrace = computeIntegralTrace(validX, validY, state.refPoint);
            if (integralTrace) {
                traces.push(integralTrace.trace);
            }
        }
        
        // Punto di riferimento
        if (state.refPoint) {
            traces.push({
                x: [state.refPoint.x],
                y: [state.refPoint.y],
                type: 'scatter',
                mode: 'markers',
                name: 'Punto di riferimento',
                marker: {
                    color: state.config.refPointColor,
                    size: 12,
                    symbol: 'circle',
                    line: { color: 'white', width: 2 },
                },
                hovertemplate: '<b>Punto</b><br>x: %{x:.4f}<br>y: %{y:.4f}<extra></extra>',
            });
        }
        
        const layout = buildLayout(data.title || 'Grafico', theme, {
            showRangeslider: true,
        });
        
        Plotly.newPlot(state.plotDiv, traces, layout, {
            responsive: true,
            displayModeBar: false,
            scrollZoom: true,
        });
    }

    // =========================================================================
    // RENDER MULTI-TRACE (equazioni, disequazioni, coniche, ecc.)
    // =========================================================================
    function renderMultiTrace(data) {
        const isDark = document.body.classList.contains('dark-mode');
        const theme = getTheme(isDark);
        
        Plotly.purge(state.plotDiv);
        
        // Applica palette se i colori non sono già definiti
        const traces = data.traces.map((trace, idx) => {
            const t = { ...trace };
            
            // Se non ha colore, assegna dalla palette
            if (t.line && !t.line.color && t.type !== 'scatter') {
                t.line.color = state.palette[idx % state.palette.length];
            }
            if (t.marker && !t.marker.color) {
                t.marker.color = state.palette[idx % state.palette.length];
            }
            
            // Tooltip uniformi
            if (!t.hovertemplate) {
                t.hovertemplate = '<b>%{fullData.name}</b><br>x: %{x:.4f}<br>y: %{y:.4f}<extra></extra>';
            }
            
            // Font per text
            if (t.mode && t.mode.includes('text')) {
                t.textfont = t.textfont || {};
                t.textfont.color = t.textfont.color || theme.text;
            }
            
            return t;
        });
        
        const layout = buildLayout(data.title || 'Grafico', theme, {
            showLegend: data.show_legend !== false,
            equalAspect: data.equal_aspect === true,
        });
        
        Plotly.newPlot(state.plotDiv, traces, layout, {
            responsive: true,
            displayModeBar: false,
            scrollZoom: true,
        });
    }

    // =========================================================================
    // RENDER 3D
    // =========================================================================
    function render3D(data) {
        const isDark = document.body.classList.contains('dark-mode');
        const theme = getTheme(isDark);
        
        Plotly.purge(state.plotDiv);
        
        let trace;
        const cs = data.colorscale || 'Viridis';
        
        if (data.is_curve) {
            trace = {
                type: 'scatter3d',
                mode: 'lines',
                x: data.x,
                y: data.y,
                z: data.z,
                line: {
                    color: data.color || state.palette[1],
                    width: 6,
                },
                name: 'Curva',
                hovertemplate: 'x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<extra></extra>',
            };
        } else {
            trace = {
                type: 'surface',
                x: data.x,
                y: data.y,
                z: data.z,
                colorscale: cs,
                contours: {
                    z: {
                        show: true,
                        usecolormap: true,
                        project: { z: true },
                    },
                },
                colorbar: {
                    title: 'u',
                    titlefont: { color: theme.text },
                    tickfont: { color: theme.text },
                },
                hovertemplate: 'x: %{x:.3f}<br>y: %{y:.3f}<br>u: %{z:.4f}<extra></extra>',
            };
        }
        
        const layout = {
            title: {
                text: data.title || 'Grafico 3D',
                font: { color: theme.text, size: 14, family: theme.fontFamily },
                x: 0.5,
                xanchor: 'center',
            },
            scene: {
                xaxis: {
                    title: 'x',
                    color: theme.text,
                    backgroundcolor: theme.bg,
                    gridcolor: theme.grid,
                    zerolinecolor: theme.zeroLine,
                },
                yaxis: {
                    title: 'y',
                    color: theme.text,
                    backgroundcolor: theme.bg,
                    gridcolor: theme.grid,
                    zerolinecolor: theme.zeroLine,
                },
                zaxis: {
                    title: 'z',
                    color: theme.text,
                    backgroundcolor: theme.bg,
                    gridcolor: theme.grid,
                    zerolinecolor: theme.zeroLine,
                },
                aspectmode: 'auto',
                camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } },
            },
            paper_bgcolor: theme.bg,
            margin: { t: 60, l: 20, r: 20, b: 20 },
            autosize: true,
            font: { family: theme.fontFamily },
        };
        
        Plotly.newPlot(state.plotDiv, [trace], layout, {
            responsive: true,
            displayModeBar: false,
        });
    }

    // =========================================================================
    // RENDER PDE ANIMATION
    // =========================================================================
    function renderPDEAnimation(data) {
        const isDark = document.body.classList.contains('dark-mode');
        const theme = getTheme(isDark);
        
        Plotly.purge(state.plotDiv);
        
        const frames = data.frames || [];
        const sliderSteps = data.slider_steps || [];
        
        const layout = {
            title: {
                text: data.title || 'PDE',
                font: { color: theme.text, size: 14, family: theme.fontFamily },
                x: 0.5,
                xanchor: 'center',
            },
            xaxis: {
                title: 'x',
                color: theme.text,
                gridcolor: theme.grid,
                zerolinecolor: theme.zeroLine,
            },
            yaxis: {
                title: 'u(x, t)',
                color: theme.text,
                gridcolor: theme.grid,
                zerolinecolor: theme.zeroLine,
                scaleanchor: 'x',
                scaleratio: 1,
            },
            paper_bgcolor: theme.bg,
            plot_bgcolor: theme.bg,
            margin: { t: 70, l: 60, r: 30, b: 100 },
            autosize: true,
            font: { family: theme.fontFamily },
            updatemenus: [{
                type: 'buttons',
                showactive: false,
                buttons: [
                    {
                        label: '▶ Play',
                        method: 'animate',
                        args: [null, {
                            frame: { duration: 50, redraw: true },
                            fromcurrent: true,
                            transition: { duration: 0 },
                        }],
                    },
                    {
                        label: '⏸ Pausa',
                        method: 'animate',
                        args: [[null], {
                            frame: { duration: 0, redraw: false },
                            mode: 'immediate',
                            transition: { duration: 0 },
                        }],
                    },
                ],
                x: 0.05,
                y: 1.15,
                xanchor: 'left',
                yanchor: 'top',
                bgcolor: theme.bg,
                bordercolor: theme.grid,
                font: { color: theme.text },
            }],
            sliders: [{
                active: 0,
                steps: sliderSteps,
                x: 0.05,
                len: 0.9,
                xanchor: 'left',
                y: 0,
                yanchor: 'top',
                pad: { t: 50, b: 10 },
                currentvalue: {
                    xanchor: 'right',
                    prefix: 't = ',
                    visible: true,
                    size: 14,
                    font: { color: theme.text },
                },
                font: { color: theme.text },
                bgcolor: theme.grid,
                bordercolor: theme.text,
            }],
        };
        
        Plotly.newPlot(state.plotDiv, data.traces, layout, {
            responsive: true,
            displayModeBar: false,
        }).then(() => {
            if (frames.length > 0) {
                Plotly.addFrames(state.plotDiv, frames);
            }
        });
    }

    // =========================================================================
    // LAYOUT COMUNE
    // =========================================================================
    function buildLayout(title, theme, opts = {}) {
        const layout = {
            title: {
                text: title,
                font: {
                    color: theme.text,
                    size: 15,
                    family: theme.fontFamily,
                    weight: 600,
                },
                x: 0.5,
                xanchor: 'center',
                pad: { t: 8, b: 8 },
            },
            xaxis: {
                title: {
                    text: 'x',
                    font: { color: theme.text, size: 12 },
                },
                gridcolor: theme.grid,
                color: theme.text,
                zerolinecolor: theme.zeroLine,
                zerolinewidth: 1.5,
                showline: false,
                ticks: 'outside',
                tickcolor: theme.grid,
                tickfont: { color: theme.tickText, size: 11 },
            },
            yaxis: {
                title: {
                    text: 'y',
                    font: { color: theme.text, size: 12 },
                },
                gridcolor: theme.grid,
                color: theme.text,
                zerolinecolor: theme.zeroLine,
                zerolinewidth: 1.5,
                showline: false,
                ticks: 'outside',
                tickcolor: theme.grid,
                tickfont: { color: theme.tickText, size: 11 },
            },
            paper_bgcolor: theme.bg,
            plot_bgcolor: theme.bg,
            margin: { t: 60, l: 60, r: 30, b: 50 },
            autosize: true,
            font: { family: theme.fontFamily },
            hovermode: 'closest',
            hoverlabel: {
                bgcolor: theme.bg,
                bordercolor: theme.accent,
                font: { color: theme.text, size: 12 },
            },
        };
        
        // Legenda
        if (opts.showLegend !== false) {
            layout.showlegend = true;
            layout.legend = {
                x: 0.02,
                y: 0.98,
                xanchor: 'left',
                yanchor: 'top',
                bgcolor: theme.legendBg,
                bordercolor: theme.grid,
                borderwidth: 1,
                font: { color: theme.text, size: 11 },
            };
        } else {
            layout.showlegend = false;
        }
        
        // Aspect ratio
        if (opts.equalAspect) {
            layout.yaxis.scaleanchor = 'x';
            layout.yaxis.scaleratio = 1;
        }
        
        // Rangeslider
        if (opts.showRangeslider) {
            layout.xaxis.rangeslider = {
                visible: true,
                thickness: 0.08,
                bgcolor: theme.bg,
                bordercolor: theme.grid,
                borderwidth: 1,
            };
            layout.margin.b = 90;
        }
        
        return layout;
    }

    // =========================================================================
    // TEMA
    // =========================================================================
    function getTheme(isDark) {
        if (isDark) {
            return {
                bg: '#1e293b',
                grid: '#334155',
                zeroLine: '#64748b',
                text: '#e2e8f0',
                tickText: '#94a3b8',
                accent: '#38bdf8',
                legendBg: 'rgba(30, 41, 59, 0.9)',
                fontFamily: "'Segoe UI', 'Inter', system-ui, sans-serif",
            };
        }
        return {
            bg: 'white',
            grid: '#f1f5f9',
            zeroLine: '#cbd5e1',
            text: '#1e293b',
            tickText: '#64748b',
            accent: '#0ea5e9',
            legendBg: 'rgba(255, 255, 255, 0.9)',
            fontFamily: "'Segoe UI', 'Inter', system-ui, sans-serif",
        };
    }

    // =========================================================================
    // CROSSHAIR
    // =========================================================================
    function toggleCrosshair() {
        state.crosshairEnabled = !state.crosshairEnabled;
        
        const coordsDiv = document.getElementById('plot-coords');
        const badge = document.getElementById('plot-badge-live');
        const btn = document.getElementById('btn-crosshair');
        
        if (state.crosshairEnabled) {
            if (coordsDiv) coordsDiv.classList.add('visible');
            if (badge) badge.classList.add('visible');
            if (btn) btn.classList.add('active');
            showToast('Crosshair attivo', 'info');
        } else {
            if (coordsDiv) coordsDiv.classList.remove('visible');
            if (badge) badge.classList.remove('visible');
            if (btn) btn.classList.remove('active');
            showToast('Crosshair disattivato', 'info');
        }
    }

    function handleMouseMove(e) {
        if (!state.crosshairEnabled || !state.plotDiv || !state.plotDiv.data) return;
        
        const rect = state.plotDiv.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        
        // Usa Plotly per convertire coordinate pixel → dati
        try {
            const xaxis = state.plotDiv._fullLayout.xaxis;
            const yaxis = state.plotDiv._fullLayout.yaxis;
            
            const xData = xaxis.p2d(x);
            const yData = yaxis.p2d(y);
            
            const coordsSpan = document.getElementById('coords-display');
            if (coordsSpan) {
                coordsSpan.textContent = 
                    `x: ${xData.toFixed(4)}, y: ${yData.toFixed(4)}`;
            }
            
            // Cursore crosshair
            state.plotDiv.style.cursor = 'crosshair';
            
        } catch (err) {
            // Ignora
        }
    }

    function handleMouseLeave() {
        if (state.plotDiv) {
            state.plotDiv.style.cursor = '';
        }
    }

    // =========================================================================
    // MARKER
    // =========================================================================
    function toggleMarkerMode() {
        state.markerModeEnabled = !state.markerModeEnabled;
        
        const btn = document.getElementById('btn-marker');
        if (state.markerModeEnabled) {
            if (btn) btn.classList.add('active');
            if (state.plotDiv) state.plotDiv.style.cursor = 'crosshair';
            showToast('Clicca sul grafico per aggiungere un marker', 'info');
        } else {
            if (btn) btn.classList.remove('active');
            if (state.plotDiv) state.plotDiv.style.cursor = '';
        }
    }

    function handlePlotClick(e) {
        // Marker mode
        if (state.markerModeEnabled && state.plotDiv && state.plotDiv.data) {
            const rect = state.plotDiv.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            
            try {
                const xaxis = state.plotDiv._fullLayout.xaxis;
                const yaxis = state.plotDiv._fullLayout.yaxis;
                const xData = xaxis.p2d(x);
                const yData = yaxis.p2d(y);
                
                state.markers.push({ x: xData, y: yData });
                
                // Re-render
                if (state.currentData) {
                    render(state.currentData);
                }
                
                showToast(`Marker aggiunto: (${xData.toFixed(3)}, ${yData.toFixed(3)})`, 'success');
            } catch (err) {
                console.warn('Errore aggiunta marker:', err);
            }
            return;
        }
        
        // RefPoint per derivata/integrale
        if ((state.derivativeVisible || state.integralVisible) && state.plotDiv && state.plotDiv.data) {
            const rect = state.plotDiv.getBoundingClientRect();
            const x = e.clientX - rect.left;
            
            try {
                const xaxis = state.plotDiv._fullLayout.xaxis;
                const xData = xaxis.p2d(x);
                
                // Trova y sulla curva
                const yData = interpolateY(xData);
                if (yData !== null) {
                    state.refPoint = { x: xData, y: yData };
                    if (state.currentData) {
                        render(state.currentData);
                    }
                }
            } catch (err) {
                console.warn('Errore refPoint:', err);
            }
        }
    }

    function interpolateY(x) {
        if (!state.currentData || !state.currentData.x) return null;
        
        const xs = state.currentData.x;
        const ys = state.currentData.y_orig;
        
        // Interpolazione lineare
        for (let i = 0; i < xs.length - 1; i++) {
            if (xs[i] <= x && x <= xs[i + 1]) {
                const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
                return ys[i] + t * (ys[i + 1] - ys[i]);
            }
        }
        return null;
    }

    // =========================================================================
    // DERIVATA VISIVA
    // =========================================================================
    function toggleDerivative() {
        state.derivativeVisible = !state.derivativeVisible;
        
        const btn = document.getElementById('btn-derivative');
        if (state.derivativeVisible) {
            if (btn) btn.classList.add('active');
            if (!state.refPoint) {
                showToast('Clicca sul grafico per scegliere il punto di tangenza', 'info');
            }
        } else {
            if (btn) btn.classList.remove('active');
            state.refPoint = null;
        }
        
        if (state.currentData) render(state.currentData);
    }

    function computeDerivativeTrace(xs, ys, refPoint) {
        const idx = findClosestIndex(xs, refPoint.x);
        if (idx < 1 || idx > xs.length - 2) return null;
        
        // Derivata numerica (differenze centrali)
        const dx = xs[idx + 1] - xs[idx - 1];
        const dy = ys[idx + 1] - ys[idx - 1];
        const slope = dy / dx;
        
        // Retta tangente: y - y0 = slope * (x - x0)
        const x0 = xs[idx];
        const y0 = ys[idx];
        
        // Estendi la tangente per una lunghezza ragionevole
        const rangeX = xs[xs.length - 1] - xs[0];
        const tangentLength = rangeX * 0.15;
        
        const x1 = x0 - tangentLength;
        const y1 = y0 - slope * tangentLength;
        const x2 = x0 + tangentLength;
        const y2 = y0 + slope * tangentLength;
        
        return {
            trace: {
                x: [x1, x2],
                y: [y1, y2],
                type: 'scatter',
                mode: 'lines',
                name: `Tangente (m = ${slope.toFixed(3)})`,
                line: {
                    color: state.config.derivativeColor,
                    width: 2,
                    dash: 'dash',
                },
                hovertemplate: 
                    `<b>Tangente</b><br>` +
                    `Pendenza: ${slope.toFixed(4)}<br>` +
                    `x: %{x:.4f}<br>y: %{y:.4f}<extra></extra>`,
            },
            slope: slope,
        };
    }

    // =========================================================================
    // INTEGRALE VISIVO
    // =========================================================================
    function toggleIntegral() {
        state.integralVisible = !state.integralVisible;
        
        const btn = document.getElementById('btn-integral');
        if (state.integralVisible) {
            if (btn) btn.classList.add('active');
            if (!state.refPoint) {
                showToast('Clicca sul grafico per scegliere il limite superiore', 'info');
            }
        } else {
            if (btn) btn.classList.remove('active');
            state.refPoint = null;
        }
        
        if (state.currentData) render(state.currentData);
    }

    function computeIntegralTrace(xs, ys, refPoint) {
        // Integrale da xs[0] a refPoint.x
        const x0 = xs[0];
        const x1 = refPoint.x;
        
        if (x1 <= x0) return null;
        
        // Estrai i punti nell'intervallo
        const areaX = [];
        const areaY = [];
        for (let i = 0; i < xs.length; i++) {
            if (xs[i] >= x0 && xs[i] <= x1) {
                areaX.push(xs[i]);
                areaY.push(ys[i]);
            }
        }
        
        if (areaX.length < 2) return null;
        
        // Calcola integrale (trapezoidale)
        let integral = 0;
        for (let i = 1; i < areaX.length; i++) {
            integral += (areaY[i] + areaY[i - 1]) * (areaX[i] - areaX[i - 1]) / 2;
        }
        
        return {
            trace: {
                x: areaX,
                y: areaY,
                type: 'scatter',
                mode: 'lines',
                name: `Area = ${integral.toFixed(4)}`,
                line: { color: 'transparent' },
                fill: 'tozeroy',
                fillcolor: state.config.integralColor,
                hovertemplate: 
                    `<b>Area sotto la curva</b><br>` +
                    `Integrale: ${integral.toFixed(4)}<br>` +
                    `x: %{x:.4f}<br>y: %{y:.4f}<extra></extra>`,
            },
            value: integral,
        };
    }

    // =========================================================================
    // ZOOM CONTROLS
    // =========================================================================
    function resetZoom() {
        if (!state.plotDiv) return;
        Plotly.relayout(state.plotDiv, {
            'xaxis.autorange': true,
            'yaxis.autorange': true,
        });
    }

    function zoomIn() {
        if (!state.plotDiv || !state.plotDiv.layout) return;
        
        const xRange = state.plotDiv.layout.xaxis.range || state.plotDiv.layout.xaxis.autorange;
        if (xRange === true || !Array.isArray(xRange)) {
            // Se autorange, applica zoom manuale
            const data = state.currentData;
            if (data && data.x) {
                const mid = (data.x[0] + data.x[data.x.length - 1]) / 2;
                const span = (data.x[data.x.length - 1] - data.x[0]) / 4;
                Plotly.relayout(state.plotDiv, {
                    'xaxis.range': [mid - span, mid + span],
                });
            }
            return;
        }
        
        const [x0, x1] = xRange;
        const mid = (x0 + x1) / 2;
        const span = (x1 - x0) / 4;
        Plotly.relayout(state.plotDiv, {
            'xaxis.range': [mid - span, mid + span],
        });
    }

    function zoomOut() {
        if (!state.plotDiv || !state.plotDiv.layout) return;
        
        const xRange = state.plotDiv.layout.xaxis.range;
        if (!Array.isArray(xRange)) {
            resetZoom();
            return;
        }
        
        const [x0, x1] = xRange;
        const mid = (x0 + x1) / 2;
        const span = (x1 - x0);
        Plotly.relayout(state.plotDiv, {
            'xaxis.range': [mid - span, mid + span],
        });
    }

    // =========================================================================
    // EXPORT
    // =========================================================================
    function exportSVG() {
        if (!state.plotDiv || !state.plotDiv.data) {
            showToast('Nessun grafico da esportare', 'warning');
            return;
        }
        
        Plotly.downloadImage(state.plotDiv, {
            format: 'svg',
            width: 1200,
            height: 800,
            filename: `analytica_${Date.now()}`,
        });
        showToast('Esportazione SVG in corso...', 'info');
    }

    async function copyToClipboard() {
        if (!state.plotDiv || !state.plotDiv.data) {
            showToast('Nessun grafico da copiare', 'warning');
            return;
        }
        
        try {
            const dataUrl = await Plotly.toImage(state.plotDiv, {
                format: 'png',
                width: 1200,
                height: 800,
            });
            
            const blob = await (await fetch(dataUrl)).blob();
            
            await navigator.clipboard.write([
                new ClipboardItem({ 'image/png': blob }),
            ]);
            
            showToast('Grafico copiato negli appunti!', 'success');
        } catch (err) {
            console.warn('Copia non supportata:', err);
            showToast('Copia non supportata dal browser. Usa il download.', 'warning');
        }
    }

    // =========================================================================
    // FULLSCREEN
    // =========================================================================
    function toggleFullscreen() {
        state.fullscreen = !state.fullscreen;
        
        const wrapper = document.getElementById('plot-wrapper');
        const icon = document.getElementById('btn-fullscreen-icon');
        
        if (!wrapper) return;
        
        if (state.fullscreen) {
            wrapper.classList.add('fullscreen');
            if (icon) icon.className = 'fas fa-compress';
        } else {
            wrapper.classList.remove('fullscreen');
            if (icon) icon.className = 'fas fa-expand';
        }
        
        // Riallinea il grafico
        setTimeout(() => {
            if (state.plotDiv && state.plotDiv.data) {
                Plotly.Plots.resize(state.plotDiv);
            }
        }, 300);
    }

    // =========================================================================
    // PARAMETRI DINAMICI (SLIDER)
    // =========================================================================
    function detectParameters(data) {
        state.params = {};
        
        if (!data || !data.x || !data.title) return;
        
        // Cerca pattern tipo 'a·sin(x)', 'sin(a*x)', 'a*x^2+b'
        // Estrae lettere singole (eccetto x, y, e, i) che appaiono come parametri
        const expr = extractExpressionFromTitle(data.title);
        if (!expr) return;
        
        // Trova tutte le lettere singole eccetto x, y, z, e, i
        const blacklist = new Set(['x', 'y', 'z', 'e', 'i', 'f']);
        const found = new Set();
        
        for (const ch of expr) {
            if (/[a-dg-hj-w]/.test(ch) && !blacklist.has(ch)) {
                found.add(ch);
            }
        }
        
        // Crea slider per ogni parametro trovato
        for (const param of found) {
            state.params[param] = {
                value: 1,
                min: -5,
                max: 5,
                step: 0.1,
                default: 1,
            };
        }
    }

    function extractExpressionFromTitle(title) {
        if (!title) return '';
        
        // Rimuovi $ e LaTeX
        let expr = title.replace(/\$[^$]*\$/g, '');
        expr = expr.replace(/\\[a-zA-Z]+/g, ' ');
        return expr;
    }

    function showParamSliders() {
        const panel = document.getElementById('param-sliders-panel');
        const list = document.getElementById('param-sliders-list');
        
        if (!panel || !list) return;
        
        list.innerHTML = '';
        
        for (const [name, param] of Object.entries(state.params)) {
            const row = document.createElement('div');
            row.className = 'param-slider-row';
            row.innerHTML = `
                <span class="param-slider-label">${name}</span>
                <input type="range" class="param-slider" 
                       id="slider-${name}"
                       min="${param.min}" max="${param.max}" step="${param.step}"
                       value="${param.value}"
                       oninput="PlotManager.onParamChange('${name}', this.value)">
                <span class="param-slider-value" id="value-${name}">${param.value.toFixed(1)}</span>
                <button class="param-slider-animate" 
                        id="anim-${name}"
                        onclick="PlotManager.toggleParamAnimation('${name}')"
                        title="Anima parametro">
                    <i class="fas fa-play"></i>
                </button>
            `;
            list.appendChild(row);
        }
        
        panel.classList.add('visible');
    }

    function hideParamSliders() {
        const panel = document.getElementById('param-sliders-panel');
        if (panel) panel.classList.remove('visible');
    }

    function onParamChange(name, value) {
        if (!state.params[name]) return;
        
        state.params[name].value = parseFloat(value);
        
        const valueSpan = document.getElementById(`value-${name}`);
        if (valueSpan) valueSpan.textContent = parseFloat(value).toFixed(1);
        
        // Re-render se ci sono parametri
        // (In una versione base, questo non cambia la curva perché la valutazione
        //  è fatta lato server; in una versione avanzata si potrebbe ricalcolare
        //  l'espressione lato client con parametri sostituiti)
    }

    function toggleParamAnimation(name) {
        if (state.animationRunning) {
            stopAnimation();
        } else {
            startAnimation(name);
        }
    }

    function startAnimation(name) {
        if (!state.params[name]) return;
        
        state.animationRunning = true;
        
        const btn = document.getElementById(`anim-${name}`);
        if (btn) {
            btn.classList.add('playing');
            btn.innerHTML = '<i class="fas fa-stop"></i>';
        }
        
        const param = state.params[name];
        let direction = 1;
        
        state.animationFrame = setInterval(() => {
            param.value += direction * param.step;
            
            if (param.value >= param.max) {
                param.value = param.max;
                direction = -1;
            } else if (param.value <= param.min) {
                param.value = param.min;
                direction = 1;
            }
            
            const slider = document.getElementById(`slider-${name}`);
            const valueSpan = document.getElementById(`value-${name}`);
            if (slider) slider.value = param.value;
            if (valueSpan) valueSpan.textContent = param.value.toFixed(1);
        }, 50);
    }

    function stopAnimation() {
        state.animationRunning = false;
        
        if (state.animationFrame) {
            clearInterval(state.animationFrame);
            state.animationFrame = null;
        }
        
        // Resetta icone
        document.querySelectorAll('.param-slider-animate').forEach(btn => {
            btn.classList.remove('playing');
            btn.innerHTML = '<i class="fas fa-play"></i>';
        });
    }

    function resetParams() {
        for (const name in state.params) {
            state.params[name].value = state.params[name].default;
            
            const slider = document.getElementById(`slider-${name}`);
            const valueSpan = document.getElementById(`value-${name}`);
            if (slider) slider.value = state.params[name].default;
            if (valueSpan) valueSpan.textContent = state.params[name].default.toFixed(1);
        }
        
        stopAnimation();
        showToast('Parametri resettati', 'info');
    }

    function toggleAnimation() {
        if (state.animationRunning) {
            stopAnimation();
        } else {
            const firstParam = Object.keys(state.params)[0];
            if (firstParam) startAnimation(firstParam);
        }
    }

    // =========================================================================
    // MULTI-CURVA (OVERLAY)
    // =========================================================================
    function addCurrentExpression() {
        const expr = document.getElementById('expression');
        if (!expr || !expr.value.trim()) {
            showToast('Nessuna espressione da aggiungere', 'warning');
            return;
        }
        
        const newCurve = {
            expr: expr.value.trim(),
            color: state.palette[state.multiCurves.length % state.palette.length],
        };
        
        state.multiCurves.push(newCurve);
        updateMultiCurvePanel();
        
        showToast(`Aggiunto: ${newCurve.expr}`, 'success');
    }

    function updateMultiCurvePanel() {
        const panel = document.getElementById('multicurve-panel');
        const list = document.getElementById('multicurve-list');
        
        if (!panel || !list) return;
        
        if (state.multiCurves.length === 0) {
            panel.style.display = 'none';
            return;
        }
        
        panel.style.display = 'block';
        list.innerHTML = state.multiCurves.map((curve, idx) => `
            <div class="multicurve-item">
                <div class="multicurve-color" style="background:${curve.color};"></div>
                <div class="multicurve-expr">${escapeHtml(curve.expr)}</div>
                <button class="multicurve-remove" onclick="PlotManager.removeMultiCurve(${idx})">
                    <i class="fas fa-times"></i>
                </button>
            </div>
        `).join('');
    }

    function removeMultiCurve(idx) {
        state.multiCurves.splice(idx, 1);
        updateMultiCurvePanel();
    }

    function clearMulticurve() {
        state.multiCurves = [];
        updateMultiCurvePanel();
        showToast('Overlay pulito', 'info');
    }

    // =========================================================================
    // TABELLA PUNTI
    // =========================================================================
    function showPointsTable() {
        if (!state.currentData || !state.currentData.x) {
            showToast('Nessun punto disponibile', 'warning');
            return;
        }
        
        const content = document.getElementById('points-table-content');
        if (!content) return;
        
        const xs = state.currentData.x;
        const ys = state.currentData.y_orig;
        
        // Prendi 20 punti equidistanti
        const N = Math.min(20, xs.length);
        const step = Math.floor(xs.length / N);
        
        let html = '<table class="table table-sm table-striped">';
        html += '<thead><tr><th>#</th><th>x</th><th>y = f(x)</th></tr></thead><tbody>';
        
        for (let i = 0; i < xs.length; i += step) {
            if (ys[i] !== null && isFinite(ys[i])) {
                html += `<tr>
                    <td>${i + 1}</td>
                    <td>${xs[i].toFixed(4)}</td>
                    <td>${ys[i].toFixed(4)}</td>
                </tr>`;
            }
        }
        
        html += '</tbody></table>';
        content.innerHTML = html;
        
        const modal = new bootstrap.Modal(document.getElementById('pointsTableModal'));
        modal.show();
    }

    function copyPointsToClipboard() {
        if (!state.currentData || !state.currentData.x) return;
        
        const xs = state.currentData.x;
        const ys = state.currentData.y_orig;
        
        let csv = 'x,y\n';
        for (let i = 0; i < xs.length; i++) {
            if (ys[i] !== null && isFinite(ys[i])) {
                csv += `${xs[i]},${ys[i]}\n`;
            }
        }
        
        navigator.clipboard.writeText(csv).then(() => {
            showToast('Tabella copiata negli appunti (CSV)', 'success');
        }).catch(() => {
            showToast('Errore copia', 'danger');
        });
    }

    // =========================================================================
    // TOOLBAR STATE
    // =========================================================================
    function updateToolbarState() {
        // I pulsanti sono già gestiti dalle rispettive funzioni toggle
    }

    // =========================================================================
    // UTILITIES
    // =========================================================================
    function hexToRgba(hex, alpha) {
        const r = parseInt(hex.slice(1, 3), 16);
        const g = parseInt(hex.slice(3, 5), 16);
        const b = parseInt(hex.slice(5, 7), 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }

    function findClosestIndex(arr, value) {
        let minDist = Infinity;
        let idx = 0;
        for (let i = 0; i < arr.length; i++) {
            const dist = Math.abs(arr[i] - value);
            if (dist < minDist) {
                minDist = dist;
                idx = i;
            }
        }
        return idx;
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    function showToast(message, type = 'info') {
        if (typeof window.showToast === 'function') {
            window.showToast(message, type);
        } else {
            console.log(`[${type}] ${message}`);
        }
    }

    // =========================================================================
    // API PUBBLICA
    // =========================================================================
    return {
        init,
        render,
        
        // Crosshair & marker
        toggleCrosshair,
        toggleMarkerMode,
        
        // Derivata & integrale
        toggleDerivative,
        toggleIntegral,
        
        // Zoom
        resetZoom,
        zoomIn,
        zoomOut,
        
        // Export
        exportSVG,
        copyToClipboard,
        
        // Fullscreen
        toggleFullscreen,
        
        // Parametri
        onParamChange,
        toggleParamAnimation,
        resetParams,
        toggleAnimation,
        
        // Multi-curva
        addCurrentExpression,
        removeMultiCurve,
        clearMulticurve,
        
        // Tabella punti
        showPointsTable,
        copyPointsToClipboard,
    };
})();

// Auto-init quando il DOM è pronto
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => PlotManager.init());
} else {
    PlotManager.init();
}