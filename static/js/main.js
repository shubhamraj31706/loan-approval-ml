document.getElementById('loanForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const form = e.target;
    const formData = new FormData(form);
    const data = Object.fromEntries(formData.entries());
    
    // UI Elements
    const btnText = document.querySelector('.btn-text');
    const btnLoader = document.getElementById('btnLoader');
    const submitBtn = document.getElementById('submitBtn');
    
    // Set loading state
    btnText.style.display = 'none';
    btnLoader.style.display = 'block';
    submitBtn.disabled = true;
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });
        
        if (!response.ok) throw new Error('Network response was not ok');
        
        const result = await response.json();
        
        if (result.error) {
            alert('Error: ' + result.error);
        } else {
            updateResults(result);
        }
    } catch (error) {
        alert('An error occurred while analyzing the profile.');
        console.error(error);
    } finally {
        // Reset loading state
        btnText.style.display = 'block';
        btnLoader.style.display = 'none';
        submitBtn.disabled = false;
    }
});

function updateResults(data) {
    const lrResult = data.logistic_regression;
    const rfResult = data.random_forest;
    
    // Calculate Overall Consensus
    const avgProb = (lrResult.approval_probability + rfResult.approval_probability) / 2;
    const isApproved = avgProb >= 50;
    
    const overallVerdict = document.getElementById('overallVerdict');
    const decisionText = document.getElementById('overallDecisionText');
    const confText = document.getElementById('overallConfidenceText');
    
    overallVerdict.style.display = 'block';
    
    if (isApproved) {
        overallVerdict.className = 'overall-verdict approved';
        decisionText.textContent = 'APPROVED';
    } else {
        overallVerdict.className = 'overall-verdict rejected';
        decisionText.textContent = 'REJECTED';
    }
    
    confText.textContent = avgProb.toFixed(1) + '%';
    
    // Update LR
    updateModelUI('lrResult', lrResult.approval_probability, lrResult.decision);
    
    // Update RF
    updateModelUI('rfResult', rfResult.approval_probability, rfResult.decision);
}

function updateModelUI(elementId, probability, decision) {
    const el = document.getElementById(elementId);
    
    const badge = el.querySelector('.badge');
    const progressBar = el.querySelector('.progress-bar');
    const probVal = el.querySelector('.prob-text .val');
    
    // Animate progress bar
    setTimeout(() => {
        progressBar.style.width = `${probability}%`;
        
        // Color based on decision
        if (decision === 'Approved') {
            progressBar.style.background = 'linear-gradient(90deg, #10b981, #34d399)';
            badge.className = 'decision badge approved';
        } else {
            progressBar.style.background = 'linear-gradient(90deg, #ef4444, #f87171)';
            badge.className = 'decision badge rejected';
        }
    }, 100); // small delay to ensure CSS transition triggers
    
    badge.textContent = decision;
    
    // Animate number counting up
    animateValue(probVal, 0, probability, 1000);
}

function animateValue(obj, start, end, duration) {
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        // easing
        const easeProgress = 1 - Math.pow(1 - progress, 3);
        
        obj.innerHTML = (start + easeProgress * (end - start)).toFixed(1) + '%';
        
        if (progress < 1) {
            window.requestAnimationFrame(step);
        }
    };
    window.requestAnimationFrame(step);
}
