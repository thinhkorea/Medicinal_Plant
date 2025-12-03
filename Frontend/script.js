document.getElementById("search-btn").addEventListener("click", async function () {
    const plantName = document.getElementById("plant-name").value;

    if (!plantName) {
        alert("Vui lòng nhập tên cây.");
        return;
    }

    try {
        const response = await fetch(`http://127.0.0.1:5000/plants/search?name=${encodeURIComponent(plantName)}`);

        if (response.ok) {
            const data = await response.json();

            // Cập nhật các phần tử trong từng vùng
            document.getElementById("plant-name-result").textContent = `${data.name}`;
            document.getElementById("scientific-name-result").textContent = `Tên khoa học: ${data.scientific_name}`;
            document.getElementById("plant-description").textContent = `${data.description}`;
            document.getElementById("plant-note").textContent = `${data.note}`;

            document.getElementById("plant-image").src = `Image_DB/${data.image_url}`; // Đường dẫn ảnh từ Flask

            document.getElementById("result-container").style.display = "block";
        } else {
            alert("Không tìm thấy cây thuốc");
        }
    } catch (error) {
        console.error("Lỗi khi tìm kiếm cây thuốc:", error);
        alert("Đã xảy ra lỗi, vui lòng thử lại.");
    }
});

const fileInput = document.getElementById("file-input");
const choosePhotoBtn = document.getElementById("choose-photo-btn");
const selectedImageContainer = document.getElementById("selected-image-container");
const selectedImage = document.getElementById("selected-image");

choosePhotoBtn.addEventListener("click", function () {
    fileInput.click();
});

fileInput.addEventListener("change", function () {
    const file = fileInput.files[0];

    if (file) {
        const reader = new FileReader();
        reader.onload = function (e) {
            selectedImage.src = e.target.result;
            selectedImageContainer.style.display = "block";
        };
        reader.readAsDataURL(file);
    }
});

document.getElementById("predict-btn").addEventListener("click", async function () {
    const fileInput = document.getElementById("file-input");
    const modelChoice = document.getElementById("model-choice").value;
    const file = fileInput.files[0];

    if (!file) {
        alert("Vui lòng chọn một ảnh.");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("model", modelChoice);

    try {
        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            body: formData,
        });

        if (response.ok) {
            const result = await response.json();
            console.log("Result:", result);

            if (result.plant) {
                const plant = result.plant;

                document.getElementById("plant-name-result").textContent = `${plant.name} (Độ chính xác: ${(
                    result.confidence * 100
                ).toFixed(2)}%)`;
                document.getElementById(
                    "scientific-name-result"
                ).textContent = `Tên khoa học: ${plant.scientific_name}`;
                document.getElementById("plant-description").textContent = plant.description;
                document.getElementById("plant-note").textContent = plant.note;
                document.getElementById("plant-image").src = `Image_DB/${plant.image_url}`;
                if (result.model_used) {
                    document.getElementById("model-used").textContent = `Mô hình đã sử dụng: ${result.model_used}`;
                } else {
                    console.error("Model used is undefined");
                    document.getElementById("model-used").textContent = "Mô hình không xác định.";
                }

                document.getElementById("result-container").style.display = "block";
            } else {
                alert(result.error || "Không tìm thấy thông tin cây.");
            }
        } else {
            alert("Lỗi khi gửi ảnh lên server.");
        }
    } catch (error) {
        console.error("Lỗi khi dự đoán:", error);
        alert("Đã xảy ra lỗi, vui lòng thử lại.");
    }
});
