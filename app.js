// app.js
const express = require('express');
const path = require('path');
const bodyParser = require('body-parser');

const app = express();

// Set up EJS as template engine
app.set('view engine', 'ejs');
app.set('views', path.join(__dirname, 'views'));

// Serve static files
app.use(express.static('public'));
app.use(bodyParser.urlencoded({ extended: true }));
app.use(bodyParser.json());

// Import routes
const predictRoute = require('./routes/predict');

// Use routes
app.use('/', predictRoute);

// Basic health check route
app.get('/health', (req, res) => {
    res.status(200).json({ 
        status: 'OK', 
        message: 'Server is running',
        timestamp: new Date().toISOString()
    });
});

// 404 handler for undefined routes - FIXED SYNTAX
app.use((req, res) => {
    console.log(`❌ 404 - Route not found: ${req.method} ${req.originalUrl}`);
    res.status(404).render('index', {
        error: 'Page not found. Please check the URL.',
        previousInput: ''
    });
});

// Global error handling middleware
app.use((error, req, res, next) => {
    console.error('💥 Global error handler:', error);
    res.status(500).render('index', {
        error: 'Sorry, there was an internal server error. Please try again.',
        previousInput: req.body.symptoms || ''
    });
});

const PORT = process.env.PORT || 3000;

app.listen(PORT, () => {
    console.log('='.repeat(50));
    console.log(`✅ Disease Prediction Server Started`);
    console.log(`✅ Server running on http://localhost:${PORT}`);
    console.log(`📁 Views directory: ${path.join(__dirname, 'views')}`);
    console.log(`📁 Static files: ${path.join(__dirname, 'public')}`);
    console.log(`🕒 Started at: ${new Date().toLocaleString()}`);
    console.log('='.repeat(50));
});

// Graceful shutdown handling
process.on('SIGTERM', () => {
    console.log('🔄 SIGTERM received, shutting down gracefully...');
    process.exit(0);
});

process.on('SIGINT', () => {
    console.log('🔄 SIGINT received, shutting down gracefully...');
    process.exit(0);
});

// Global error handlers to prevent crashes
process.on('uncaughtException', (error) => {
    console.error('🆘 Uncaught Exception:', error);
    console.error('Stack trace:', error.stack);
});

process.on('unhandledRejection', (reason, promise) => {
    console.error('🆘 Unhandled Rejection at:', promise, 'reason:', reason);
});