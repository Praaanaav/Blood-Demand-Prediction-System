/**
 * Blood Demand Prediction System - Frontend Application
 * =====================================================
 * 
 * This JavaScript file handles:
 * - API communication with Flask backend
 * - Chart.js visualizations for historical and predicted data
 * - Dynamic UI updates and user interactions
 * 
 * Author: Blood Demand Prediction System
 * Purpose: 3rd Year ML Project - Hospital Blood Bank Inventory Planning
 */

const API_BASE_URL = '';

let historicalChart = null;
let predictionChart = null;
let combinedChart = null;

document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

async function initializeApp() {
    showLoading(true);
    
    try {
        await Promise.all([
            fetchHistoricalData(),
            fetchPredictions(),
            fetchModelMetrics()
        ]);
    } catch (error) {
        console.error('Error initializing app:', error);
        alert('Error loading data. Please refresh the page.');
    } finally {
        showLoading(false);
    }
    
    setupEventListeners();
}

function setupEventListeners() {
    document.getElementById('refreshBtn').addEventListener('click', refreshAllData);
    document.getElementById('forecastDays').addEventListener('change', fetchPredictions);
    document.getElementById('historicalDays').addEventListener('change', fetchHistoricalData);
}

async function refreshAllData() {
    showLoading(true);
    
    try {
        await Promise.all([
            fetchHistoricalData(),
            fetchPredictions(),
            fetchModelMetrics()
        ]);
    } catch (error) {
        console.error('Error refreshing data:', error);
    } finally {
        showLoading(false);
    }
}

async function fetchHistoricalData() {
    const days = document.getElementById('historicalDays').value;
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/historical?days=${days}`);
        const result = await response.json();
        
        updateHistoricalChart(result.data);
        updateCombinedChart();
        
        return result;
    } catch (error) {
        console.error('Error fetching historical data:', error);
        throw error;
    }
}

async function fetchPredictions() {
    const days = document.getElementById('forecastDays').value;
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/predict?days=${days}`);
        const result = await response.json();
        
        updatePredictionChart(result.predictions);
        updateMetricsCards(result.analytics);
        updatePredictionsTable(result.predictions);
        updateCombinedChart();
        
        return result;
    } catch (error) {
        console.error('Error fetching predictions:', error);
        throw error;
    }
}

async function fetchModelMetrics() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/metrics`);
        const result = await response.json();
        
        document.getElementById('mae').textContent = result.metrics.mae + ' units';
        document.getElementById('rmse').textContent = result.metrics.rmse + ' units';
        document.getElementById('r2').textContent = result.metrics.r2_score;
        document.getElementById('mape').textContent = result.metrics.mape + '%';
        
        return result;
    } catch (error) {
        console.error('Error fetching model metrics:', error);
        throw error;
    }
}

function updateMetricsCards(analytics) {
    document.getElementById('totalDemand').textContent = analytics.total_predicted_demand;
    document.getElementById('avgDemand').textContent = analytics.avg_daily_demand;
    document.getElementById('peakDemand').textContent = analytics.peak_demand;
    document.getElementById('peakDay').textContent = formatDate(analytics.peak_day);
    
    const trendEl = document.getElementById('trend');
    trendEl.textContent = analytics.trend.charAt(0).toUpperCase() + analytics.trend.slice(1);
    trendEl.className = 'metric-value trend ' + analytics.trend;
}

function updateHistoricalChart(data) {
    const ctx = document.getElementById('historicalChart').getContext('2d');
    
    const labels = data.map(d => formatDate(d.date));
    const values = data.map(d => d.blood_demand);
    
    if (historicalChart) {
        historicalChart.destroy();
    }
    
    historicalChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Blood Demand (units)',
                data: values,
                borderColor: '#2c3e50',
                backgroundColor: 'rgba(44, 62, 80, 0.1)',
                borderWidth: 2,
                fill: true,
                tension: 0.3,
                pointRadius: 2,
                pointHoverRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            },
            scales: {
                x: {
                    display: true,
                    title: {
                        display: true,
                        text: 'Date'
                    },
                    ticks: {
                        maxTicksLimit: 10
                    }
                },
                y: {
                    display: true,
                    title: {
                        display: true,
                        text: 'Blood Units'
                    },
                    beginAtZero: false
                }
            },
            interaction: {
                mode: 'nearest',
                axis: 'x',
                intersect: false
            }
        }
    });
}

function updatePredictionChart(predictions) {
    const ctx = document.getElementById('predictionChart').getContext('2d');
    
    const labels = predictions.map(p => formatDate(p.date));
    const values = predictions.map(p => p.predicted_demand);
    const backgroundColors = predictions.map(p => {
        switch(p.confidence) {
            case 'high': return 'rgba(39, 174, 96, 0.7)';
            case 'medium': return 'rgba(243, 156, 18, 0.7)';
            case 'low': return 'rgba(196, 30, 58, 0.7)';
            default: return 'rgba(44, 62, 80, 0.7)';
        }
    });
    
    if (predictionChart) {
        predictionChart.destroy();
    }
    
    predictionChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Predicted Demand (units)',
                data: values,
                backgroundColor: backgroundColors,
                borderColor: backgroundColors.map(c => c.replace('0.7', '1')),
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                },
                tooltip: {
                    callbacks: {
                        afterLabel: function(context) {
                            const prediction = predictions[context.dataIndex];
                            return `Confidence: ${prediction.confidence}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    display: true,
                    title: {
                        display: true,
                        text: 'Date'
                    }
                },
                y: {
                    display: true,
                    title: {
                        display: true,
                        text: 'Blood Units'
                    },
                    beginAtZero: false
                }
            }
        }
    });
}

async function updateCombinedChart() {
    const ctx = document.getElementById('combinedChart').getContext('2d');
    
    const historicalDays = document.getElementById('historicalDays').value;
    const forecastDays = document.getElementById('forecastDays').value;
    
    try {
        const [historicalRes, predictionsRes] = await Promise.all([
            fetch(`${API_BASE_URL}/api/historical?days=${historicalDays}`).then(r => r.json()),
            fetch(`${API_BASE_URL}/api/predict?days=${forecastDays}`).then(r => r.json())
        ]);
        
        const historicalData = historicalRes.data;
        const predictions = predictionsRes.predictions;
        
        const historicalLabels = historicalData.map(d => formatDate(d.date));
        const historicalValues = historicalData.map(d => d.blood_demand);
        
        const predictionLabels = predictions.map(p => formatDate(p.date));
        const predictionValues = predictions.map(p => p.predicted_demand);
        
        const allLabels = [...historicalLabels, ...predictionLabels];
        
        const historicalDataset = [...historicalValues, ...Array(predictions.length).fill(null)];
        const predictionDataset = [...Array(historicalData.length - 1).fill(null), historicalValues[historicalValues.length - 1], ...predictionValues];
        
        if (combinedChart) {
            combinedChart.destroy();
        }
        
        combinedChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: allLabels,
                datasets: [
                    {
                        label: 'Historical Data',
                        data: historicalDataset,
                        borderColor: '#2c3e50',
                        backgroundColor: 'rgba(44, 62, 80, 0.1)',
                        borderWidth: 2,
                        fill: true,
                        tension: 0.3,
                        pointRadius: 1,
                        pointHoverRadius: 5
                    },
                    {
                        label: 'Predictions',
                        data: predictionDataset,
                        borderColor: '#c41e3a',
                        backgroundColor: 'rgba(196, 30, 58, 0.1)',
                        borderWidth: 3,
                        borderDash: [5, 5],
                        fill: true,
                        tension: 0.3,
                        pointRadius: 3,
                        pointHoverRadius: 6
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: {
                        display: true,
                        position: 'top'
                    },
                    tooltip: {
                        mode: 'index',
                        intersect: false
                    }
                },
                scales: {
                    x: {
                        display: true,
                        title: {
                            display: true,
                            text: 'Date'
                        },
                        ticks: {
                            maxTicksLimit: 15
                        }
                    },
                    y: {
                        display: true,
                        title: {
                            display: true,
                            text: 'Blood Units'
                        },
                        beginAtZero: false
                    }
                },
                interaction: {
                    mode: 'nearest',
                    axis: 'x',
                    intersect: false
                }
            }
        });
    } catch (error) {
        console.error('Error updating combined chart:', error);
    }
}

function updatePredictionsTable(predictions) {
    const tbody = document.getElementById('predictionsBody');
    tbody.innerHTML = '';
    
    predictions.forEach(prediction => {
        const row = document.createElement('tr');
        
        const confidenceClass = `confidence-${prediction.confidence}`;
        
        row.innerHTML = `
            <td>${formatDate(prediction.date)}</td>
            <td>${prediction.day_of_week}</td>
            <td><strong>${prediction.predicted_demand}</strong> units</td>
            <td class="${confidenceClass}">${prediction.confidence.toUpperCase()}</td>
        `;
        
        tbody.appendChild(row);
    });
}

function formatDate(dateStr) {
    const date = new Date(dateStr);
    const options = { month: 'short', day: 'numeric' };
    return date.toLocaleDateString('en-US', options);
}

function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (show) {
        overlay.classList.add('active');
    } else {
        overlay.classList.remove('active');
    }
}
