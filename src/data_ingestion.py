import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk_document(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Loads a local text file and splits it into smaller, overlapping chunks
    using smart structural separators like newlines and spaces.
    """
    print(f"Reading file from: {file_path}")
    
    # 1. Direct file reading
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find the file at {file_path}")
        
    with open(file_path, "r", encoding="utf-8") as f:
        text_content = f.read()
        
    print(f"Successfully loaded document. Total character count: {len(text_content)}")

    # 2. Initialize the Recursive Character Text Splitter
    # This splitter prioritizes splitting by double newlines (paragraphs), 
    # then single newlines (sentences), and finally spaces (words).
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    # 3. Perform the chunking
    # we wrap our text string in a list because the splitter can process multiple inputs
    chunks = text_splitter.split_text(text_content)
    
    print(f"Document split into {len(chunks)} distinct chunks.\n")
    return chunks


if __name__ == "__main__":
    # This block allows us to run and test this file directly in the terminal
    # We will use a mock sample file inside our data folder
    sample_path = os.path.join("data", "sample_knowledge.txt")
    
    # Create the sample file automatically if it doesn't exist yet
    if not os.path.exists(sample_path):
        os.makedirs("data", exist_ok=True)
        with open(sample_path, "w", encoding="utf-8") as f:
            f.write(
                "Convolutional Neural Networks (CNNs) are specialized deep learning architectures "
                "designed primarily for processing structured grid data like images. They rely on "
                "convolutional layers that apply filters to detect spatial hierarchies and patterns. "
                "Pooling layers are often interspersed to reduce dimensionality.\n\n"
                "Options trading involves contracts giving the buyer the right, but not the obligation, "
                "to buy or sell an asset at a predetermined price. The key metrics used to evaluate "
                "options risk are known as the Greeks. These include Delta, which measures sensitivity "
                "to the underlying asset price, and Gamma, which measures the rate of change of Delta. "
                "Vega measures sensitivity to volatility, while Theta captures time decay."
            )

    # Execute the function with a small chunk size to see the splitting action clearly
    document_chunks = load_and_chunk_document(sample_path, chunk_size=200, chunk_overlap=30)
    
    # Print out the chunks to visually inspect them
    for index, chunk in enumerate(document_chunks):
        print(f"--- Chunk {index + 1} ({len(chunk)} chars) ---")
        print(chunk)
        print("-" * 30)