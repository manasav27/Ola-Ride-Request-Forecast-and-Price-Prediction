document.addEventListener("DOMContentLoaded", function () {
    const text = "Welcome to Ola Ride Fare Predictor!";
    const typingText = document.getElementById("typing-text");
    let i = 0;

    function typeWriter() {
        if (i < text.length) {
            typingText.innerHTML += text.charAt(i);
            i++;
            setTimeout(typeWriter, 80);
        }
    }

    typeWriter();
});
