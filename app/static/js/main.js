// Main JavaScript file for common functionality

// Show explain link if models exist
document.addEventListener('DOMContentLoaded', async () => {
    // Check if we're on the train page and training is complete
    if (window.location.pathname === '/') {
        const statusResponse = await fetch('/api/train/status');
        const status = await statusResponse.json();
        
        if (status.completed) {
            const explainLink = document.getElementById('explain-link');
            if (explainLink) {
                explainLink.style.display = 'inline-block';
            }
        }
    }
});

